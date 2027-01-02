# TinAI capacity-comparison prompts

This is a separate 30-prompt evaluation set for the capacity experiment. It is not part of either training corpus, is never used for tokenizer training, and is not used for gradient updates.

Use the exact wording for every experiment. Start a fresh chat for each prompt. The evaluator supplies a single user turn in chat format. Keep generation settings and seed policy identical across variants.

## 1. Casual conversation

1. I just finished a project that took me several days.
2. What do you think makes a good teacher?
3. I am trying to understand a new subject, but it feels confusing.
4. Can you explain that idea in a different way?
5. What is a useful habit someone could build?

## 2. Direct factual questions

6. What is the purpose of roots on a plant?
7. Why does ice float on liquid water?
8. What is the difference between a continent and a country?
9. What does a thermometer measure?
10. Why do objects cast shadows?

## 3. Natural science explanations

11. How does a bird use its wings to fly?
12. Why does the Moon appear to change shape during the month?
13. What happens to a puddle after the Sun comes out?
14. How do bees help flowering plants?
15. Why can mountains affect the weather nearby?

## 4. Everyday knowledge and observation

16. Why do bridges need strong supports?
17. What information belongs on a clear set of directions?
18. How does a library help a community?
19. Why are schedules useful when several people share a task?
20. What might make a material suitable for building a rain jacket?

## 5. History and technology

21. Why did the printing press make books easier to spread?
22. What is one important difference between a train and a car?
23. How did refrigeration change food storage?
24. Why do computers represent information using bits?
25. How can a map help someone plan an unfamiliar journey?

## 6. Open-ended discussion

26. What makes a scientific explanation convincing?
27. Why can solving a problem require trying more than one approach?
28. What are some advantages and disadvantages of working in a group?
29. How could someone check whether a claim they read is reliable?
30. What would be a good first question to ask when studying an unfamiliar topic?

## Scoring

Score each response manually, without knowing which model produced it when practical.

Give 0, 1, or 2 points for each:
- Relevance: does it answer the actual prompt?
- Completeness: does it address the central request?
- Coherence: do its ideas follow one another?
- Grammar and readability: is it understandable English?
- Topic consistency: does it stay on topic?

Maximum: 10. Record factual accuracy separately as verified correct, partly correct / uncertain, incorrect, or not applicable. Do not infer factuality from fluency.

Report individual answers and per-category averages. A model that produces fluent but false answers must not be ranked as the winner.
