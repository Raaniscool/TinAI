# TinAI corpus design and provenance

TinAI starts with four separate corpora. Every training source is an original human-authored work, distributed as a plain-text Project Gutenberg ebook and marked "Public domain in the USA" on its catalog page at the time this manifest was assembled.

| Corpus | What it contributes | Source works |
|---|---|---|
| Narrative fiction | Description, narration, character actions, scene changes, and dialogue embedded in stories | Alice's Adventures in Wonderland; Frankenstein; The Adventures of Sherlock Holmes |
| Drama | Script dialogue, questions, replies, direct address, commands, and expressive language | The Complete Works of William Shakespeare |
| Civic essays | Persuasive argument, claims, explanations, transitions, and formal prose | The Federalist Papers; Common Sense |
| Expository writing | Historical explanation, scientific prose, definitions, and writing instruction | The Story of Mankind; The Origin of Species review by Thomas Henry Huxley; The Elements of Style |

## Source inventory

- #11 — Alice's Adventures in Wonderland, Lewis Carroll, https://www.gutenberg.org/ebooks/11
- #84 — Frankenstein; or, The Modern Prometheus, Mary Wollstonecraft Shelley, https://www.gutenberg.org/ebooks/84
- #1661 — The Adventures of Sherlock Holmes, Arthur Conan Doyle, https://www.gutenberg.org/ebooks/1661
- #100 — The Complete Works of William Shakespeare, William Shakespeare, https://www.gutenberg.org/ebooks/100
- #18 — The Federalist Papers, Alexander Hamilton, John Jay, and James Madison, https://www.gutenberg.org/ebooks/18
- #147 — Common Sense, Thomas Paine, https://www.gutenberg.org/ebooks/147
- #754 — The Story of Mankind, Hendrik Willem van Loon, https://www.gutenberg.org/ebooks/754
- #2929 — The Origin of Species review, Thomas Henry Huxley, https://www.gutenberg.org/ebooks/2929
- #37134 — The Elements of Style, William Strunk, https://www.gutenberg.org/ebooks/37134

## Human-authorship and filtering rules

1. TinAI downloads the ebook's plain-text file, not its HTML catalog page.
2. TinAI does not use Project Gutenberg's automatically generated catalog summaries.
3. The trainer removes the standard Project Gutenberg start/end license boilerplate before tokenization.
4. The initial trainer uses a maximum of 25,000 words per book. This is a balancing cap, not a claim that the books are equally sized.
5. Each genre gets its own transition table. In "all" mode, the generator chooses among genres that know the current context, rather than simply pooling every raw count. This reduces domination by the largest text collection.

## Rights and limits

The catalog records for these editions identify them as public domain in the United States. This is not a worldwide legal conclusion. Check local law before downloading or redistributing texts outside the United States. Project Gutenberg's own license/trademark conditions are separate from the underlying public-domain status of each book:

- https://www.gutenberg.org/policy/license.html
- https://www.gutenberg.org/policy/permission.html

The downloaded text files are created locally under data/raw/ and are not committed to this repository by default.
