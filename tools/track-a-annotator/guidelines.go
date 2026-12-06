package main

import (
	"strings"

	"github.com/charmbracelet/x/ansi"
)

func guidelinesDocument() string {
	blocks := []string{
		bold.Render("Whose emotion is it, and what in the text supports it?") +
			" Label the speaker’s perceived emotion.",
		"For each label, point to wording, tone, or a reaction that supports it. The cue can be implicit. " +
			"The topic, someone else’s reaction, or your own reaction as a reader is insufficient on its own.",
		"“She was furious. I took notes.” → No target emotion. A customer breaking a device could annoy or " +
			"surprise the writer, but the summary has to give evidence of the writer’s reaction.",
		bold.Render("Anger:") + " Irritation, frustration, or hostility. Criticism or disagreement alone is not anger.\n" +
			"“I disagree with that policy” → No target emotion.\n“I’m fed up with this policy” → Anger.",
		bold.Render("Fear:") + " Anxiety, alarm, or worry about a possible outcome. Indecision alone is not fear.\n" +
			"“I don’t know which option to pick” → No target emotion.\n“I’m worried I’ll lose my files” → Fear.",
		bold.Render("Joy:") + " Happiness, delight, or pleased relief. Judge positive words in context.\n" +
			"“Great, it finally works!” → Joy.\n“Great, it broke again” → Anger.",
		bold.Render("Sadness:") + " Sorrow, grief, or disappointment. A setback alone doesn’t show sorrow or disappointment.\n" +
			"“The audio stopped working” → No target emotion.\n“I’m gutted I missed the call” → Sadness.",
		bold.Render("Surprise:") + " Look for the speaker’s reaction or an expectation they signal was overturned.\n" +
			"“The port broke” → No target emotion.\n“I couldn’t believe it broke” → Surprise.\n" +
			"“It went better than I expected!” can support Joy + Surprise if both cues are present.",
		bold.Render("Select every emotion the text supports.") + " “I’m thrilled we won, but nervous about the final.” → Joy + Fear.",
		"A good, bad, or unusual event alone doesn’t establish the speaker’s emotion. “My train was canceled.” → No target emotion.",
		bold.Render("Mark Needs review if a second reasonable reading would change which labels you select.") +
			" For example, “I couldn’t stop shaking” could signal fear, excitement, or cold. " +
			"Choose No target emotion without a flag if you’re confident none apply. Needs review is available during live annotation.",
	}
	return strings.Join(blocks, "\n\n")
}

func russianGuidelinesDocument() string {
	blocks := []string{
		bold.Render("Чья это эмоция и что в тексте на неё указывает?") + " Отмечайте эмоцию говорящего.",
		"Для каждой метки найдите опору в словах, тоне или реакции говорящего. Эмоция может быть выражена косвенно. " +
			"Одной темы, реакции другого человека или вашей собственной реакции как читателя недостаточно.",
		"«Она была в ярости. Я делал заметки» → Нет целевой эмоции. Если клиент сломал устройство, " +
			"это могло вызвать у автора раздражение или удивление, но в тексте должно быть что-то, что указывает на его реакцию.",
		bold.Render("Гнев (Anger):") + " Раздражение, досада или враждебность. Критика или несогласие сами по себе не означают гнев.\n" +
			"«Я не согласен с этой политикой» → Нет целевой эмоции.\n«Мне уже надоела эта политика» → Гнев.",
		bold.Render("Страх (Fear):") + " Тревога, испуг или беспокойство о возможном исходе. Одной нерешительности недостаточно.\n" +
			"«Не знаю, какой вариант выбрать» → Нет целевой эмоции.\n«Боюсь, что потеряю свои файлы» → Страх.",
		bold.Render("Радость (Joy):") + " Счастье, восторг или приятное облегчение. Оценивайте положительные слова в контексте.\n" +
			"«Отлично, наконец-то заработало!» → Радость.\n«Отлично, опять сломалось» → Гнев.",
		bold.Render("Печаль (Sadness):") + " Грусть, горе или разочарование. Ищите признаки грусти или разочарования: самой неудачи недостаточно.\n" +
			"«Звук пропал» → Нет целевой эмоции.\n«Я ужасно расстроен, что пропустил звонок» → Печаль.",
		bold.Render("Удивление (Surprise):") + " Ищите реакцию говорящего или указание на то, что произошло не то, чего он ожидал.\n" +
			"«Разъём сломался» → Нет целевой эмоции.\n«Я не мог поверить, что он сломался» → Удивление.\n" +
			"«Всё прошло лучше, чем я ожидал!» может выражать радость и удивление, если текст даёт основания для обеих меток.",
		bold.Render("Отмечайте все эмоции, для которых есть основания в тексте.") + " «Я в восторге от нашей победы, но волнуюсь перед финалом.» → Радость + Страх.",
		"Хорошее, плохое или необычное событие само по себе не указывает на эмоцию говорящего. «Мой поезд отменили» → Нет целевой эмоции.",
		bold.Render("Отметьте Needs review («Нужна проверка»), если другая обоснованная трактовка изменила бы набор меток.") +
			" Например, «Меня не переставало трясти» может означать страх, волнение или холод. " +
			"Если вы уверены, что ни одна метка не подходит, выберите No target emotion («Нет целевой эмоции») без флажка. " +
			"Флажок Needs review доступен только при рабочей разметке, после практики.",
	}
	return strings.Join(blocks, "\n\n")
}

func (m *app) currentGuidelines() *scrollArea {
	if m.translated {
		return &m.russianGuidelines
	}
	return &m.guidelines
}

func (m *app) guidelinesHeading() string {
	if m.translated {
		return "Рекомендации"
	}
	return "Guidelines"
}

// Show only whole paragraphs, so a partially visible example is never misleading.
func (m *app) guidelinesPreview(width, height int) []string {
	if height < 4 {
		return nil
	}
	blocks := strings.Split(m.currentGuidelines().content, "\n\n")
	var lines []string
	for i, block := range blocks {
		wrapped := strings.Split(ansi.Wrap(block, width, ""), "\n")
		needed := len(wrapped)
		if i > 0 {
			needed++ // separate paragraphs
		}
		if i < len(blocks)-1 {
			needed++ // reserve the full-guide hint
		}
		if len(lines)+needed > height {
			if len(lines) > 0 {
				action := "Full guidelines"
				if m.translated {
					action = "Все рекомендации"
				}
				lines = append(lines, hint("g", action))
			}
			break
		}
		if i > 0 {
			lines = append(lines, "")
		}
		lines = append(lines, wrapped...)
	}
	return lines
}
