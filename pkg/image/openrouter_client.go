package image

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"
)

// OpenRouterImageClient implements image generation using OpenRouter's Chat Completions API
// See: https://openrouter.ai/docs/guides/overview/multimodal/image-generation
type OpenRouterImageClient struct {
	BaseURL    string
	APIKey     string
	Model      string
	HTTPClient *http.Client
}

// OpenRouterChatRequest represents the chat completion request structure
type OpenRouterChatRequest struct {
	Model      string                  `json:"model"`
	Messages   []OpenRouterChatMessage `json:"messages"`
	Modalities []string                `json:"modalities,omitempty"`
}

type OpenRouterChatMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"` // string or []OpenRouterContentPart
}

type OpenRouterContentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL *struct {
		URL string `json:"url"`
	} `json:"image_url,omitempty"`
}

// OpenRouterChatResponse represents the chat completion response structure
type OpenRouterChatResponse struct {
	ID      string `json:"id"`
	Choices []struct {
		Message struct {
			Role    string `json:"role"`
			Content string `json:"content"`
			Images  []struct {
				URL      string `json:"url"`
				ImageURL any    `json:"image_url"`
				B64JSON  string `json:"b64_json"`
				Base64   string `json:"base64"`
			} `json:"images"`
		} `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
		Code    int    `json:"code"`
	} `json:"error,omitempty"`
}

func NewOpenRouterImageClient(baseURL, apiKey, model string) *OpenRouterImageClient {
	// Ensure BaseURL points to OpenRouter API root
	if baseURL == "" {
		baseURL = "https://openrouter.ai/api/v1"
	}
	// Trim trailing slash and ensure it ends with /v1 if not present (heuristic)
	// But usually user provides full base url. Let's trust user or normalize.
	baseURL = strings.TrimSuffix(baseURL, "/")

	return &OpenRouterImageClient{
		BaseURL: baseURL,
		APIKey:  apiKey,
		Model:   model,
		HTTPClient: &http.Client{
			Timeout: 120 * time.Second, // Image generation might take time
		},
	}
}

func (c *OpenRouterImageClient) GenerateImage(prompt string, opts ...ImageOption) (*ImageResult, error) {
	options := &ImageOptions{
		Size:    "1024x1024", // Default size
		Quality: "standard",
	}

	for _, opt := range opts {
		opt(options)
	}

	model := c.Model
	if options.Model != "" {
		model = options.Model
	}

	// Map common incorrect model IDs to correct OpenRouter IDs
	modelMap := map[string]string{
		"black-forest-labs/flux-1-schnell": "black-forest-labs/flux-schnell",
		"black-forest-labs/flux-1-dev":     "black-forest-labs/flux-dev",
		"black-forest-labs/flux-1-pro":     "black-forest-labs/flux-pro",
	}
	if correctID, ok := modelMap[model]; ok {
		fmt.Printf("[OpenRouter Image] Mapping model ID from %s to %s\n", model, correctID)
		model = correctID
	}

	// Construct Chat Completion Request
	var messages []OpenRouterChatMessage

	if len(options.ReferenceImages) > 0 {
		// Multimodal message
		parts := []OpenRouterContentPart{
			{
				Type: "text",
				Text: prompt,
			},
		}
		for _, imgURL := range options.ReferenceImages {
			parts = append(parts, OpenRouterContentPart{
				Type: "image_url",
				ImageURL: &struct {
					URL string `json:"url"`
				}{
					URL: imgURL,
				},
			})
		}
		messages = []OpenRouterChatMessage{
			{
				Role:    "user",
				Content: parts,
			},
		}
	} else {
		// Text-only message
		messages = []OpenRouterChatMessage{
			{
				Role:    "user",
				Content: prompt,
			},
		}
	}

	reqBody := OpenRouterChatRequest{
		Model:      model,
		Messages:   messages,
		Modalities: []string{"image"}, // Explicitly request image modality for OpenRouter
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("marshal request: %w", err)
	}

	// Use /chat/completions endpoint with robust URL construction
	baseURL := strings.TrimSuffix(c.BaseURL, "/")
	var url string

	if strings.HasSuffix(baseURL, "/chat/completions") {
		url = baseURL
	} else if strings.HasSuffix(baseURL, "/v1") {
		url = baseURL + "/chat/completions"
	} else if strings.HasSuffix(baseURL, "/api") {
		url = baseURL + "/v1/chat/completions"
	} else if strings.Contains(baseURL, "openrouter.ai") && !strings.Contains(baseURL, "/api/v1") {
		// If it's openrouter.ai but missing the API path, add it
		url = baseURL + "/api/v1/chat/completions"
	} else {
		// Fallback
		url = baseURL + "/chat/completions"
	}

	fmt.Printf("[OpenRouter Image] Final Request URL: %s\n", url)
	fmt.Printf("[OpenRouter Image] Model: %s\n", model)
	fmt.Printf("[OpenRouter Image] Body: %s\n", string(jsonData))

	req, err := http.NewRequest("POST", url, bytes.NewBuffer(jsonData))
	if err != nil {
		return nil, fmt.Errorf("create request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	authHeader := "Bearer " + c.APIKey
	req.Header.Set("Authorization", authHeader)
	
	// OpenRouter specific headers
	req.Header.Set("HTTP-Referer", "https://github.com/chatfire-AI/huobao-drama")
	req.Header.Set("X-Title", "Huobao Drama")

	// Log headers (masked)
	maskedKey := ""
	if len(c.APIKey) > 8 {
		maskedKey = c.APIKey[:4] + "..." + c.APIKey[len(c.APIKey)-4:]
	}
	fmt.Printf("[OpenRouter Image] Headers: Authorization=Bearer %s, HTTP-Referer=%s\n", maskedKey, req.Header.Get("HTTP-Referer"))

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

	fmt.Printf("[OpenRouter Image] Raw Response: %s\n", string(body))

	var result OpenRouterChatResponse
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, fmt.Errorf("parse response: %w, body: %s", err, string(body))
	}

	if result.Error != nil {
		return nil, fmt.Errorf("openrouter error: %s", result.Error.Message)
	}

	if len(result.Choices) == 0 {
		return nil, fmt.Errorf("no content returned")
	}

	content := result.Choices[0].Message.Content
	images := result.Choices[0].Message.Images
	
	var imageURL string
	if len(images) > 0 {
		rawImage := images[0].URL
		if rawImage == "" {
			switch v := images[0].ImageURL.(type) {
			case string:
				rawImage = v
			case map[string]any:
				if url, ok := v["url"].(string); ok {
					rawImage = url
				} else if b64, ok := v["b64_json"].(string); ok {
					rawImage = b64
				}
			}
		}
		if rawImage == "" {
			rawImage = images[0].B64JSON
		}
		if rawImage == "" {
			rawImage = images[0].Base64
		}
		imageURL = normalizeImageData(rawImage)
		fmt.Printf("[OpenRouter Image] Extracted URL from Images field: %s\n", imageURL[:min(50, len(imageURL))])
	} else {
		// Extract image URL from Markdown content: ![image](url) or just url
		imageURL = extractURL(content)
		if imageURL == "" {
			// Fallback: assume the last word that starts with http is the URL
			words := strings.Fields(content)
			for i := len(words) - 1; i >= 0; i-- {
				if strings.HasPrefix(words[i], "http") {
					imageURL = words[i]
					break
				}
			}
		}
	}

	if imageURL == "" {
		imageURL = extractImageFromRawBody(string(body))
	}

	if imageURL == "" {
		return nil, fmt.Errorf("failed to extract image URL from content: %s, raw: %s", content, string(body))
	}

	return &ImageResult{
		Status:    "completed",
		ImageURL:  imageURL,
		Completed: true,
	}, nil
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func normalizeImageData(raw string) string {
	value := strings.TrimSpace(raw)
	if value == "" {
		return ""
	}
	if strings.HasPrefix(value, "http://") || strings.HasPrefix(value, "https://") {
		return value
	}
	if strings.HasPrefix(value, "data:image/") {
		return value
	}
	if isLikelyBase64(value) {
		return "data:image/png;base64," + value
	}
	return value
}

func isLikelyBase64(s string) bool {
	if len(s) < 100 {
		return false
	}
	for _, r := range s {
		if (r >= 'a' && r <= 'z') ||
			(r >= 'A' && r <= 'Z') ||
			(r >= '0' && r <= '9') ||
			r == '+' || r == '/' || r == '=' ||
			r == '-' || r == '_' {
			continue
		}
		return false
	}
	return true
}

func extractImageFromRawBody(raw string) string {
	reDataURL := regexp.MustCompile(`data:image\/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=_-]+`)
	if match := reDataURL.FindString(raw); match != "" {
		return match
	}

	reB64Field := regexp.MustCompile(`"(?:b64_json|base64)"\s*:\s*"([A-Za-z0-9+/=_-]{200,})"`)
	if m := reB64Field.FindStringSubmatch(raw); len(m) > 1 {
		return "data:image/png;base64," + m[1]
	}

	return ""
}

func (c *OpenRouterImageClient) GetTaskStatus(taskID string) (*ImageResult, error) {
	return nil, fmt.Errorf("not supported for OpenRouter")
}

// extractURL tries to find an image URL in markdown format or plain text
func extractURL(text string) string {
	// 1. Try Markdown format: ![...](url)
	start := strings.Index(text, "](")
	if start != -1 {
		rest := text[start+2:]
		end := strings.Index(rest, ")")
		if end != -1 {
			return rest[:end]
		}
	}

	// 2. Try simple URL format: (url)
	start = strings.Index(text, "(")
	if start != -1 {
		rest := text[start+1:]
		end := strings.Index(rest, ")")
		if end != -1 && strings.HasPrefix(rest[:end], "http") {
			return rest[:end]
		}
	}

	// 3. Try plain URL if it's the only thing in the text
	trimmed := strings.TrimSpace(text)
	if strings.HasPrefix(trimmed, "http") && !strings.Contains(trimmed, " ") {
		return trimmed
	}

	return ""
}
