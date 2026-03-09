package main

import (
	"fmt"
	"net/http"
	"os"
	"time"
)

func main() {
	fmt.Println("HTTP_PROXY:", os.Getenv("HTTP_PROXY"))
	fmt.Println("HTTPS_PROXY:", os.Getenv("HTTPS_PROXY"))
	fmt.Println("http_proxy:", os.Getenv("http_proxy"))
	fmt.Println("https_proxy:", os.Getenv("https_proxy"))

	client := &http.Client{
		Timeout: 10 * time.Minute,
	}

	req, err := http.NewRequest("GET", "https://openrouter.ai/api/v1/models", nil)
	if err != nil {
		fmt.Println("Error creating request:", err)
		return
	}

	resp, err := client.Do(req)
	if err != nil {
		fmt.Println("Error making request:", err)
		return
	}
	defer resp.Body.Close()

	fmt.Println("Response status:", resp.Status)
}
