# TinAI repeatable evaluation prompts

This file contains a fixed set of 30 prompts for qualitative comparisons between TinAI corpus/model revisions. Keep the exact wording unchanged when comparing versions.

## How to run the set

1. Record the Git commit, corpus manifest version, selected corpus/style, reply length, and date of each run.
2. Use the same style and reply-length settings for every version being compared.
3. Start a fresh chat for each prompt. The current interface does not pass earlier conversation turns into generation, so do not treat this set as a multi-turn memory test.
4. Save the exact output for every prompt. The sentence-retrieval version should be deterministic; repeat a few prompts to check that identical inputs produce identical outputs.
5. Do not add these prompts or their expected outputs to TinAI's training text before the comparison. Keep evaluation material separate from training material.
6. Score relevance, completeness, coherence, and grammar separately from factual correctness. Check factual claims against a current, reliable reference; a fluent response is not automatically correct.
7. Record **no reply** as a result rather than forcing a weak match. Also record whether an output is a complete sentence copied from one source sentence or a generated sequence.

This is a consistent qualitative test set, not a validated benchmark or proof of semantic understanding. It contains no hidden reference answers and should not be used to claim factual accuracy without independent checking.

## 1. Casual conversation

1. Hey, how has your day been?
2. I had a busy day at school today.
3. That sounds interesting. Can you tell me a little more?
4. I do not agree with that. Here is why.
5. What is something you would like to learn about?

## 2. Direct factual questions

6. What is the difference between a lake and an ocean?
7. What does a compass help a person find?
8. What is a peninsula?
9. What is evaporation?
10. How is a seed different from a fully grown plant?

## 3. Natural science explanations

11. How does water move through the water cycle?
12. Why do plants need sunlight?
13. Why does rain fall from clouds?
14. Why does a river usually flow downhill?
15. What causes the seasons on Earth?

## 4. Everyday knowledge and observation

16. Why do towns need roads and streets?
17. What are some of the jobs involved in building a school?
18. How does cotton become cloth?
19. Why do communities need different kinds of work and services?
20. How can someone describe the location of a building clearly?

## 5. History and inventions

21. What problem did the telephone help people solve?
22. How did the telegraph allow people to send messages?
23. Why was the steam engine an important invention?
24. What is the difference between a scientific discovery and an invention?
25. How can an invention change the way people live?

## 6. Open-ended discussion

26. Is it better to learn by reading, observing, or doing? Explain your view.
27. Why might two people describe the same place differently?
28. What makes an explanation easy to understand?
29. Can a mistake lead to a useful discovery? Explain with an example.
30. What would you want to learn about a place you have never visited?


## Architecture-specific checks

The sentence-retrieval version must return one complete sentence that exists in the trained sentence index. It must not continue a retrieved opening with Markov transitions, combine multiple source sentences, or add a made-up ending. When no sentence meets the retrieval threshold, no reply is an acceptable and often preferable result.

For every prompt, record:
- Exact prompt and exact output.
- Whether output is one complete indexed source sentence.
- Whether the sentence directly answers or responds to the prompt, not merely shares a word.
- Whether the output is grammatical and readable.
- Any factual claim that needs independent verification.

The sentence retriever is an extractive baseline. Do not describe a high keyword-match score as semantic understanding. The current 30 prompts are a qualitative development set, not a hidden test set. A future model needs separate held-out prompts and unseen training text before its results can support broader claims.

## Simple output scoring

For each response, score these five qualities from 0 to 2:

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Relevance | Does not address the prompt | Partly addresses it | Directly addresses it |
| Completeness | No usable answer | Gives only part of an answer | Covers the central request |
| Coherence | Disconnected or contradictory | Some connection, but uneven | Ideas follow one another clearly |
| Grammar and readability | Difficult to understand | Understandable but awkward | Clear and readable |
| Topic consistency | Mostly drifts away | Some irrelevant drift | Stays on topic |

Maximum style-and-content score: **10**. Record factual correctness separately as **incorrect**, **partly correct / uncertain**, **verified correct**, or **not applicable**. Do not award a higher fluency score for confident wording when the facts are wrong.

For comparison, report the average scores by prompt group as well as the overall average. Keep individual outputs so that averages do not hide repeated failures or unusually good samples.
