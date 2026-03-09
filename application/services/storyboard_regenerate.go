package services

import (
	"fmt"

	models "github.com/drama-generator/backend/domain/models"
	"github.com/drama-generator/backend/pkg/ai"
	"github.com/drama-generator/backend/pkg/utils"
	"github.com/gin-gonic/gin"
)

// RegenerateStoryboardAttributes 重新生成单个分镜的属性
func (s *StoryboardService) RegenerateStoryboardAttributes(storyboardID uint, model string, language string) (string, error) {
	// 1. 获取目标分镜
	var targetSB models.Storyboard
	if err := s.db.First(&targetSB, storyboardID).Error; err != nil {
		return "", fmt.Errorf("storyboard not found: %w", err)
	}

	// 2. 获取上下文（前一个和后一个分镜）
	var prevSB, nextSB models.Storyboard
	// 获取前一个
	s.db.Where("episode_id = ? AND storyboard_number < ?", targetSB.EpisodeID, targetSB.StoryboardNumber).
		Order("storyboard_number DESC").First(&prevSB)
	// 获取后一个
	s.db.Where("episode_id = ? AND storyboard_number > ?", targetSB.EpisodeID, targetSB.StoryboardNumber).
		Order("storyboard_number ASC").First(&nextSB)

	// 3. 构建 Prompt
	systemPrompt := s.promptI18n.GetStoryboardSystemPromptWithLang(language)

	// 构建上下文描述
	contextDesc := ""
	if prevSB.ID != 0 {
		contextDesc += fmt.Sprintf("上一镜 (Shot %d):\n动作: %s\n对话: %s\n结果: %s\n\n",
			prevSB.StoryboardNumber, getString(prevSB.Action), getString(prevSB.Dialogue), getString(prevSB.Result))
	}
	contextDesc += fmt.Sprintf("当前镜 (Shot %d - 待优化):\n动作: %s\n对话: %s\n结果: %s\n氛围: %s\n\n",
		targetSB.StoryboardNumber, getString(targetSB.Action), getString(targetSB.Dialogue), getString(targetSB.Result), getString(targetSB.Atmosphere))
	if nextSB.ID != 0 {
		contextDesc += fmt.Sprintf("下一镜 (Shot %d):\n动作: %s\n对话: %s\n\n",
			nextSB.StoryboardNumber, getString(nextSB.Action), getString(nextSB.Dialogue))
	}

	// 国际化输出要求
	var outputReq string
	if s.promptI18n.IsEnglishByLang(language) {
		outputReq = `Please return a JSON object directly (do not include in markdown code block), containing the following fields:
{
  "title": "...",
  "shot_type": "...",
  "angle": "...",
  "movement": "...",
  "time": "...",
  "location": "...",
  "action": "...",
  "dialogue": "...",
  "result": "...",
  "atmosphere": "...",
  "emotion": "...",
  "duration": 5,
  "bgm_prompt": "...", // Describe atmosphere, rhythm, emotion. E.g.: "Intense orchestral music"
  "sound_effect": "..." // Describe key sound effects. E.g.: "Footsteps, wind"
}
Note:
1. duration must be between 4-8 seconds.
2. bgm_prompt and sound_effect must use English.`
	} else {
		outputReq = `请直接返回一个JSON对象（不要包含在markdown代码块中），包含以下字段：
{
  "title": "...",
  "shot_type": "...",
  "angle": "...",
  "movement": "...",
  "time": "...",
  "location": "...",
  "action": "...",
  "dialogue": "...",
  "result": "...",
  "atmosphere": "...",
  "emotion": "...",
  "duration": 5,
  "bgm_prompt": "...", // 必须使用中文描述，例如：激昂的管弦乐
  "sound_effect": "..." // 必须使用中文描述，例如：脚步声、风声
}
注意：
1. duration必须在4-8秒之间。
2. bgm_prompt 和 sound_effect 必须使用中文。`
	}

	prompt := fmt.Sprintf(`%s

请根据上下文，优化并重新生成中间这个镜头（Shot %d）的所有属性。
保持对话内容不变（除非为空需要根据上下文补充），但优化动作描述、画面结果、氛围、运镜等，使其更具画面感和连贯性。

【上下文信息】
%s

【输出格式】
%s
`, systemPrompt, targetSB.StoryboardNumber, contextDesc, outputReq)

	// 4. 创建异步任务
	task, err := s.taskService.CreateTask("storyboard_regenerate", fmt.Sprintf("%d", storyboardID))
	if err != nil {
		return "", fmt.Errorf("创建任务失败: %w", err)
	}

	s.log.Infow("Regenerating storyboard asynchronously", "task_id", task.ID, "storyboard_id", storyboardID)

	// 5. 启动后台处理
	go s.processStoryboardRegeneration(task.ID, storyboardID, model, prompt)

	return task.ID, nil
}

// processStoryboardRegeneration 后台处理分镜重生成
func (s *StoryboardService) processStoryboardRegeneration(taskID string, storyboardID uint, model, prompt string) {
	// 更新任务状态
	if err := s.taskService.UpdateTaskStatus(taskID, "processing", 10, "正在优化分镜..."); err != nil {
		s.log.Errorw("Failed to update task status", "error", err, "task_id", taskID)
		return
	}

	// 调用 AI
	var text string
	var err error
	if model != "" {
		client, getErr := s.aiService.GetAIClientForModel("text", model)
		if getErr != nil {
			s.log.Warnw("Failed to get client for specified model, using default", "model", model, "error", getErr)
			text, err = s.aiService.GenerateText(prompt, "", ai.WithMaxTokens(2000))
		} else {
			text, err = client.GenerateText(prompt, "", ai.WithMaxTokens(2000))
		}
	} else {
		text, err = s.aiService.GenerateText(prompt, "", ai.WithMaxTokens(2000))
	}

	if err != nil {
		s.log.Errorw("Failed to regenerate storyboard", "error", err, "task_id", taskID)
		s.taskService.UpdateTaskError(taskID, err)
		return
	}

	// 解析结果
	var updates map[string]interface{}
	if err := utils.SafeParseAIJSON(text, &updates); err != nil {
		s.log.Errorw("Failed to parse AI response", "error", err, "response", text, "task_id", taskID)
		s.taskService.UpdateTaskError(taskID, fmt.Errorf("解析结果失败: %w", err))
		return
	}

	// 更新分镜
	// 复用 UpdateStoryboard 逻辑（它会自动重新生成 video_prompt）
	// 注意：UpdateStoryboard 接收 string ID
	if err := s.UpdateStoryboard(fmt.Sprintf("%d", storyboardID), updates); err != nil {
		s.log.Errorw("Failed to update storyboard in DB", "error", err, "task_id", taskID)
		s.taskService.UpdateTaskError(taskID, err)
		return
	}

	// 更新任务完成
	s.taskService.UpdateTaskStatus(taskID, "completed", 100, "分镜优化完成")
	s.taskService.UpdateTaskResult(taskID, gin.H{"updates": updates})
}
