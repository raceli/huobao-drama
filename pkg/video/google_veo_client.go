package video

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

type GoogleVeoClient struct {
	BaseURL    string
	APIKey     string
	Model      string
	HTTPClient *http.Client
}

// Google Veo Request (assuming standard Vertex AI / GenAI structure)
// Note: This structure is based on typical Google Cloud AI Platform request patterns
// as the public Veo API documentation might vary.
type GoogleVeoRequest struct {
	Instances []struct {
		Prompt string `json:"prompt"`
		Image  *struct {
			BytesBase64Encoded string `json:"bytesBase64Encoded,omitempty"`
			GcsUri             string `json:"gcsUri,omitempty"`
			MimeType           string `json:"mimeType,omitempty"`
		} `json:"image,omitempty"`
	} `json:"instances"`
	Parameters struct {
		SampleCount int    `json:"sampleCount,omitempty"`
		AspectRatio string `json:"aspectRatio,omitempty"`
		Duration    string `json:"duration,omitempty"` // legacy compatibility
		DurationSec int    `json:"durationSeconds,omitempty"`
	} `json:"parameters,omitempty"`
}

type GoogleVeoResponse struct {
	Name        string `json:"name"`
	Done        bool   `json:"done"`
	Predictions []struct {
		Video struct {
			BytesBase64Encoded string `json:"bytesBase64Encoded"`
			GcsUri             string `json:"gcsUri"`
		} `json:"video"`
	} `json:"predictions"`
	GeneratedVideos []struct {
		Video struct {
			URI string `json:"uri"`
		} `json:"video"`
	} `json:"generatedVideos"`
	Response struct {
		GeneratedVideos []struct {
			Video struct {
				URI string `json:"uri"`
			} `json:"video"`
		} `json:"generatedVideos"`
		GenerateVideoResponse struct {
			GeneratedSamples []struct {
				Video struct {
					URI string `json:"uri"`
				} `json:"video"`
			} `json:"generatedSamples"`
		} `json:"generateVideoResponse"`
	} `json:"response"`
	Error struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
		Status  string `json:"status"`
	} `json:"error,omitempty"`
}

func NewGoogleVeoClient(baseURL, apiKey, model string) *GoogleVeoClient {
	// Default to Vertex AI endpoint if base URL is not provided
	if baseURL == "" {
		// This is a placeholder default. User should typically provide the full endpoint
		// e.g. https://us-central1-aiplatform.googleapis.com/v1/projects/PROJECT_ID/locations/us-central1/publishers/google/models/veo-001:predict
		baseURL = "https://us-central1-aiplatform.googleapis.com/v1"
	}

	return &GoogleVeoClient{
		BaseURL:    baseURL,
		APIKey:     apiKey,
		Model:      model,
		HTTPClient: &http.Client{
			Timeout: 300 * time.Second,
		},
	}
}

func (c *GoogleVeoClient) GenerateVideo(imageURL, prompt string, opts ...VideoOption) (*VideoResult, error) {
	options := &VideoOptions{
		Duration:    5,
		AspectRatio: "16:9",
	}

	for _, opt := range opts {
		opt(options)
	}

	normalizedModel := normalizeVeoModel(c.Model)
	if options.Model != "" {
		normalizedModel = normalizeVeoModel(options.Model)
	}
	if normalizedModel == "veo-3.0-generate-001" {
		if options.Duration < 4 || options.Duration > 8 {
			options.Duration = 5
		}
	}

	effectiveImageURL := imageURL
	if options.FirstFrameURL != "" {
		effectiveImageURL = options.FirstFrameURL
	}
	if effectiveImageURL == "" && len(options.ReferenceImageURLs) > 0 {
		effectiveImageURL = options.ReferenceImageURLs[0]
	}
	if effectiveImageURL == "" && options.LastFrameURL != "" {
		effectiveImageURL = options.LastFrameURL
	}

	effectivePrompt := prompt
	if options.FirstFrameURL != "" || options.LastFrameURL != "" || len(options.ReferenceImageURLs) > 0 {
		effectivePrompt = fmt.Sprintf("%s\n\nTimeline constraints: start from the first reference frame, keep motion coherent through keyframes, and converge to the ending frame.", prompt)
	}

	isGeminiAPI := isGeminiBaseURL(c.BaseURL)

	var geminiReqBody any
	var vertexReqBody any
	if isGeminiAPI {
		// Gemini/Generative Language API (Veo)
		type gmVideoRequest struct {
			Prompt string `json:"prompt"`
			Image  *struct {
				ImageBytes string `json:"imageBytes,omitempty"`
				GcsURI     string `json:"gcsUri,omitempty"`
			} `json:"image,omitempty"`
			Config struct {
				NumberOfVideos int    `json:"numberOfVideos,omitempty"`
				AspectRatio    string `json:"aspectRatio,omitempty"`
				Duration       int    `json:"durationSeconds,omitempty"`
			} `json:"config,omitempty"`
		}

		gmReq := gmVideoRequest{
			Prompt: effectivePrompt,
		}
		gmReq.Config.NumberOfVideos = 1
		gmReq.Config.AspectRatio = options.AspectRatio
		gmReq.Config.Duration = options.Duration

		if effectiveImageURL != "" {
			image := &struct {
				ImageBytes string `json:"imageBytes,omitempty"`
				GcsURI     string `json:"gcsUri,omitempty"`
			}{}
			if len(effectiveImageURL) > 5 && effectiveImageURL[:5] == "gs://" {
				image.GcsURI = effectiveImageURL
			} else if b64 := extractImageBase64(effectiveImageURL); b64 != "" {
				image.ImageBytes = b64
			}
			gmReq.Image = image
		}
		geminiReqBody = gmReq

		// Fallback payload for :predict / :predictLongRunning
		vertexReq := GoogleVeoRequest{}
		instance := struct {
			Prompt string `json:"prompt"`
			Image  *struct {
				BytesBase64Encoded string `json:"bytesBase64Encoded,omitempty"`
				GcsUri             string `json:"gcsUri,omitempty"`
				MimeType           string `json:"mimeType,omitempty"`
			} `json:"image,omitempty"`
		}{
			Prompt: effectivePrompt,
		}
		if effectiveImageURL != "" {
			if len(effectiveImageURL) > 5 && effectiveImageURL[:5] == "gs://" {
				instance.Image = &struct {
					BytesBase64Encoded string `json:"bytesBase64Encoded,omitempty"`
					GcsUri             string `json:"gcsUri,omitempty"`
					MimeType           string `json:"mimeType,omitempty"`
				}{GcsUri: effectiveImageURL}
			} else if b64 := extractImageBase64(effectiveImageURL); b64 != "" {
				instance.Image = &struct {
					BytesBase64Encoded string `json:"bytesBase64Encoded,omitempty"`
					GcsUri             string `json:"gcsUri,omitempty"`
					MimeType           string `json:"mimeType,omitempty"`
				}{
					BytesBase64Encoded: b64,
					MimeType:           extractImageMimeType(effectiveImageURL),
				}
			}
		}
		vertexReq.Instances = append(vertexReq.Instances, instance)
		vertexReq.Parameters.SampleCount = 1
		vertexReq.Parameters.AspectRatio = options.AspectRatio
		vertexReq.Parameters.DurationSec = options.Duration
		vertexReqBody = vertexReq
	} else {
		// Vertex AI endpoint
		vertexReq := GoogleVeoRequest{}
		instance := struct {
			Prompt string `json:"prompt"`
			Image  *struct {
				BytesBase64Encoded string `json:"bytesBase64Encoded,omitempty"`
				GcsUri             string `json:"gcsUri,omitempty"`
				MimeType           string `json:"mimeType,omitempty"`
			} `json:"image,omitempty"`
		}{
			Prompt: effectivePrompt,
		}

		if effectiveImageURL != "" {
			if len(effectiveImageURL) > 5 && effectiveImageURL[:5] == "gs://" {
				instance.Image = &struct {
					BytesBase64Encoded string `json:"bytesBase64Encoded,omitempty"`
					GcsUri             string `json:"gcsUri,omitempty"`
					MimeType           string `json:"mimeType,omitempty"`
				}{GcsUri: effectiveImageURL}
			} else if b64 := extractImageBase64(effectiveImageURL); b64 != "" {
				instance.Image = &struct {
					BytesBase64Encoded string `json:"bytesBase64Encoded,omitempty"`
					GcsUri             string `json:"gcsUri,omitempty"`
					MimeType           string `json:"mimeType,omitempty"`
				}{
					BytesBase64Encoded: b64,
					MimeType:           extractImageMimeType(effectiveImageURL),
				}
			}
		}
		vertexReq.Instances = append(vertexReq.Instances, instance)
		vertexReq.Parameters.SampleCount = 1
		vertexReq.Parameters.AspectRatio = options.AspectRatio
		vertexReq.Parameters.DurationSec = options.Duration
		vertexReqBody = vertexReq
		geminiReqBody = vertexReq
	}

	geminiJSON, err := json.Marshal(geminiReqBody)
	if err != nil {
		return nil, fmt.Errorf("marshal gemini request: %w", err)
	}
	vertexJSON, err := json.Marshal(vertexReqBody)
	if err != nil {
		return nil, fmt.Errorf("marshal vertex request: %w", err)
	}

	candidateURLs := c.buildGenerateURLs(isGeminiAPI)
	var body []byte
	var respStatus int
	var lastErr error
	for i, requestURL := range candidateURLs {
		fmt.Printf("[GoogleVeo] Try request URL (%d/%d): %s\n", i+1, len(candidateURLs), requestURL)

		payload := geminiJSON
		if strings.Contains(requestURL, ":predict") {
			payload = vertexJSON
		}

		req, err := http.NewRequest("POST", requestURL, bytes.NewBuffer(payload))
		if err != nil {
			return nil, fmt.Errorf("create request: %w", err)
		}
		req.Header.Set("Content-Type", "application/json")
		if isGeminiAPI {
			req.Header.Set("x-goog-api-key", c.APIKey)
		} else {
			req.Header.Set("Authorization", "Bearer "+c.APIKey)
		}

		resp, err := c.HTTPClient.Do(req)
		if err != nil {
			lastErr = fmt.Errorf("send request: %w", err)
			continue
		}

		body, err = io.ReadAll(resp.Body)
		respStatus = resp.StatusCode
		resp.Body.Close()
		if err != nil {
			lastErr = fmt.Errorf("read response: %w", err)
			continue
		}

		if respStatus == http.StatusNotFound && i < len(candidateURLs)-1 {
			fmt.Printf("[GoogleVeo] 404 for URL %s, trying fallback\n", requestURL)
			continue
		}
		break
	}
	if lastErr != nil && len(body) == 0 {
		return nil, lastErr
	}
	if respStatus != http.StatusOK {
		return nil, fmt.Errorf("API error (status %d): %s", respStatus, string(body))
	}

	var result GoogleVeoResponse
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, fmt.Errorf("parse response: %w", err)
	}

	if result.Error.Message != "" {
		return nil, fmt.Errorf("google veo error: %s", result.Error.Message)
	}

	if len(result.Predictions) == 0 {
		// For long-running APIs, operation name may be returned first
		if result.Name == "" && len(result.GeneratedVideos) == 0 && len(result.Response.GeneratedVideos) == 0 {
			return nil, fmt.Errorf("no predictions returned")
		}
	}

	videoResult := &VideoResult{Status: "processing"}
	videoResult.VideoURL = extractVideoURL(result)

	if videoResult.VideoURL != "" {
		videoResult.Completed = true
		videoResult.Status = "completed"
		videoResult.TaskID = fmt.Sprintf("veo-%d", time.Now().UnixNano())
		return videoResult, nil
	}

	if result.Name != "" {
		videoResult.TaskID = result.Name
		videoResult.Completed = false
		return videoResult, nil
	}

	return videoResult, nil
}

func (c *GoogleVeoClient) GetTaskStatus(taskID string) (*VideoResult, error) {
	isGeminiAPI := isGeminiBaseURL(c.BaseURL)
	url := c.buildOperationURL(taskID, isGeminiAPI)

	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, fmt.Errorf("create request: %w", err)
	}
	if isGeminiAPI {
		req.Header.Set("x-goog-api-key", c.APIKey)
	} else {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}

	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("send request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("read response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("API error (status %d): %s", resp.StatusCode, string(body))
	}

	var result GoogleVeoResponse
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, fmt.Errorf("parse response: %w", err)
	}
	if result.Error.Message != "" {
		return &VideoResult{
			TaskID:    taskID,
			Error:     result.Error.Message,
			Status:    "failed",
			Completed: true,
		}, nil
	}

	videoURL := extractVideoURL(result)

	if videoURL != "" {
		return &VideoResult{
			TaskID:    taskID,
			Status:    "completed",
			Completed: true,
			VideoURL:  videoURL,
		}, nil
	}

	// Check if the operation is marked as done but no video was found
	if result.Done {
		return &VideoResult{
			TaskID:    taskID,
			Status:    "failed",
			Completed: true,
			Error:     "Task completed but no video URL found in response",
		}, nil
	}

	return &VideoResult{
		TaskID:    taskID,
		Status:    "processing",
		Completed: false,
	}, nil
}

func isGeminiBaseURL(baseURL string) bool {
	return strings.Contains(baseURL, "generativelanguage.googleapis.com")
}

func normalizeVeoModel(model string) string {
	switch strings.TrimSpace(strings.ToLower(model)) {
	case "", "veo-2.0", "veo2", "veo-2":
		return "veo-2.0-generate-001"
	case "veo3", "veo-3", "veo-3.0":
		return "veo-3.0-generate-001"
	default:
		return model
	}
}

func (c *GoogleVeoClient) buildGenerateURLs(isGeminiAPI bool) []string {
	base := strings.TrimSuffix(c.BaseURL, "/")
	if !isGeminiAPI {
		if strings.Contains(base, ":predict") || strings.Contains(base, ":predictLongRunning") || strings.Contains(base, ":generateVideos") {
			return []string{base}
		}
		model := normalizeVeoModel(c.Model)
		return []string{fmt.Sprintf("%s/projects/{project}/locations/{location}/publishers/google/models/%s:predictLongRunning", base, model)}
	}

	if strings.Contains(base, ":generateVideos") {
		return []string{
			appendAPIKey(base, c.APIKey),
			appendAPIKey(strings.Replace(base, ":generateVideos", ":predictLongRunning", 1), c.APIKey),
			appendAPIKey(strings.Replace(base, ":generateVideos", ":predict", 1), c.APIKey),
		}
	}
	model := normalizeVeoModel(c.Model)
	if strings.Contains(base, "/v1beta") || strings.Contains(base, "/v1") {
		return []string{
			appendAPIKey(fmt.Sprintf("%s/models/%s:generateVideos", base, model), c.APIKey),
			appendAPIKey(fmt.Sprintf("%s/models/%s:predictLongRunning", base, model), c.APIKey),
			appendAPIKey(fmt.Sprintf("%s/models/%s:predict", base, model), c.APIKey),
		}
	}
	return []string{
		appendAPIKey(fmt.Sprintf("%s/v1beta/models/%s:generateVideos", base, model), c.APIKey),
		appendAPIKey(fmt.Sprintf("%s/v1beta/models/%s:predictLongRunning", base, model), c.APIKey),
		appendAPIKey(fmt.Sprintf("%s/v1beta/models/%s:predict", base, model), c.APIKey),
	}
}

func (c *GoogleVeoClient) buildOperationURL(taskID string, isGeminiAPI bool) string {
	base := strings.TrimSuffix(c.BaseURL, "/")
	if strings.HasPrefix(taskID, "http://") || strings.HasPrefix(taskID, "https://") {
		if isGeminiAPI {
			return appendAPIKey(taskID, c.APIKey)
		}
		return taskID
	}
	if isGeminiAPI {
		task := strings.TrimPrefix(taskID, "/")
		if strings.Contains(base, "/v1beta") || strings.Contains(base, "/v1") {
			return appendAPIKey(fmt.Sprintf("%s/%s", base, task), c.APIKey)
		}
		return appendAPIKey(fmt.Sprintf("%s/v1beta/%s", base, task), c.APIKey)
	}
	return fmt.Sprintf("%s/%s", base, strings.TrimPrefix(taskID, "/"))
}

func appendAPIKey(rawURL, apiKey string) string {
	u, err := url.Parse(rawURL)
	if err != nil {
		return rawURL
	}
	q := u.Query()
	if q.Get("key") == "" {
		q.Set("key", apiKey)
	}
	u.RawQuery = q.Encode()
	return u.String()
}

func extractImageBase64(imageURL string) string {
	if imageURL == "" {
		return ""
	}
	if idx := strings.Index(imageURL, "base64,"); idx >= 0 {
		return imageURL[idx+7:]
	}
	if _, err := base64.StdEncoding.DecodeString(imageURL); err == nil {
		return imageURL
	}
	return ""
}

func extractImageMimeType(imageURL string) string {
	if strings.HasPrefix(imageURL, "data:") {
		semi := strings.Index(imageURL, ";")
		if semi > 5 {
			return imageURL[5:semi]
		}
	}
	return "image/png"
}

func extractVideoURL(result GoogleVeoResponse) string {
	if len(result.GeneratedVideos) > 0 {
		return result.GeneratedVideos[0].Video.URI
	}
	if len(result.Response.GeneratedVideos) > 0 {
		return result.Response.GeneratedVideos[0].Video.URI
	}
	if len(result.Response.GenerateVideoResponse.GeneratedSamples) > 0 {
		return result.Response.GenerateVideoResponse.GeneratedSamples[0].Video.URI
	}
	if len(result.Predictions) > 0 {
		if result.Predictions[0].Video.GcsUri != "" {
			return result.Predictions[0].Video.GcsUri
		}
		if result.Predictions[0].Video.BytesBase64Encoded != "" {
			return "data:video/mp4;base64," + result.Predictions[0].Video.BytesBase64Encoded
		}
	}
	return ""
}
