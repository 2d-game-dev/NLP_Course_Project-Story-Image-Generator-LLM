# Illustrated Story Generator with Generative AI

**NLP Course Project** — National Polytechnic University of Armenia (Natural Language Processing)

A system that automatically writes a short illustrated story from a few user inputs (theme, genre, characters, setting, point of view). A language model writes the story, an image model draws one picture per scene, and the program lays out text and pictures as a PDF book.

Everything runs **for free** in Google Colab on a T4 GPU, using open models from Hugging Face.

---

## Task objectives

The course assignment asked for:

1. A system that automatically creates illustrated stories using generative AI.
2. A study of generative text and image models, and the system requirements.
3. Processing of user parameters: theme, genre, characters and other settings.
4. Automatic generation of the story structure, plot, characters and scenes with a language model.
5. Automatic creation of text prompts from the scenes, and image generation from those prompts.
6. Combining the generated text and images into illustrated story pages.
7. Conclusions.

---

## How it works

```
User input (theme, genre, setting, POV, characters)
        │
        ▼
1. Parameter handling ── validation, text cleaning, keyword extraction (regex + NLTK)
        │
        ▼
2. Retrieval (RAG) ───── similar human-written stories from the WritingPrompts dataset
        │                 (sentence embeddings + FAISS) used as style examples
        ▼
3. Character profiles ── LLM expands each character: name, role, personality, appearance
        │
        ▼
4. Outline ───────────── LLM writes a title + one summary per scene
        │
        ▼
5. Scene writing ─────── LLM writes each scene; NLTK checks tense and point of view,
        │                 a stricter retry is made if a scene drifts
        ▼
6. Scene → image prompt  LLM writes one visual sentence per scene; character names are
        │                 replaced with visual descriptions (e.g. "old man (white beard...)");
        │                 prompt is fitted to the 77-token CLIP limit
        ▼
7. Image generation ──── SDXL-Turbo, one image per scene (same seed for consistency)
        │
        ▼
8. Page layout ───────── one scene per page: image + text → illustrated_story.pdf
```

### Part 1 — Text
- **Parameter handling:** the `StoryParameterHandler` class checks every input (allowed genres and settings, 1–3 characters, 500–2000 words, 3–6 scenes), cleans the text and extracts keywords with NLTK tokenization and stopword removal.
- **RAG:** 5,000 stories from the WritingPrompts dataset are embedded with `all-MiniLM-L6-v2` and indexed with FAISS (cosine similarity). The two most similar past-tense stories are shown to the LLM as *style references only*. The copy overlap (shared 6-word phrases) is measured to make sure the model doesn't copy them.
- **Generation:** Qwen2.5-3B-Instruct creates character profiles, an outline and then each scene. Each scene receives the outline and the last sentences of the previous scene for continuity.
- **Quality checks (NLTK):** part-of-speech tagging measures the share of present-tense verbs, pronoun counting detects point-of-view drift, repeated sentences are removed, and cut-off sentences are trimmed.

### Part 2 — Images and pages
- **Visual descriptions:** the LLM describes the single most visual moment of each scene. If it fails, a fallback picks the sentence with the most nouns and adjectives (POS tagging).
- **Character descriptors:** the image model doesn't know who "Mira" is, so names are replaced with descriptions. Gender, age group and type (wizard, knight, …) are guessed from the profile and the story text; a manual override is available.
- **Images:** SDXL-Turbo (a latent diffusion model) generates 512×512 images in 3 steps.
- **Layout:** `fpdf2` builds an A4 PDF with the title, one image and the text of one scene per page.

---

## Models and libraries

| Component | Used |
|---|---|
| Language model | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (Transformer, fp16) |
| Image model | [stabilityai/sdxl-turbo](https://huggingface.co/stabilityai/sdxl-turbo) (latent diffusion) |
| Sentence embeddings | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Retrieval dataset | [euclaise/writingprompts](https://huggingface.co/datasets/euclaise/writingprompts) |
| Libraries | `transformers`, `diffusers`, `accelerate`, `torch`, `nltk`, `sentence-transformers`, `faiss-cpu`, `datasets`, `fpdf2` |
| Hardware | Google Colab free tier, NVIDIA T4 GPU |

---

## How to run

1. Open the notebook in Google Colab.
2. **Runtime → Change runtime type → T4 GPU.**
3. Fill in the form in **Step 8**: theme, genre, setting, point of view, word count, number of scenes and 1–3 characters (with optional appearance).
4. **Runtime → Run all.** The first run takes about 10–15 minutes because the models are downloaded; later runs take about 5–8 minutes.
5. The PDF `illustrated_story.pdf` is downloaded at the end. `story_result.json` and `image_prompts.json` hold the full text, statistics and prompts.

**Supported options**

| Parameter | Values |
|---|---|
| Genre | fantasy, horror |
| Setting | modern, medieval, isekai, cyberpunk, victorian |
| Point of view | first, second or third person (for 1st/2nd person, the first character is the narrator) |
| Characters | 1–3 |
| Length | 500–2000 words, 3–6 scenes |

If a character is drawn with the wrong gender, set it by hand in the Part 2 settings, for example `GENDER_OVERRIDE = {"Old Tobin": "male"}`.

---

## Results

Example input: *"A young lighthouse keeper discovers that the lighthouse beam is the only thing keeping ancient sea creatures away from the village"*, fantasy, medieval, third person, 1200 words, 4 scenes, characters **Mira** (16-year-old apprentice, red braided hair) and **Old Tobin** (grumpy lighthouse keeper).

Two versions of the pipeline are included:

- **Version 1 (base pipeline, main result):** a complete story with a clear arc (conflict → discovery → battle → reconciliation), consistent past tense and third person. After the character-descriptor fix, Mira (red hair, red cloak) and Old Tobin (white beard) look the same across images.
- **Version 2 (+ anti-repetition prompting):** adds stricter rules: every scene must contain a new event, the model is told which events already happened, and 4-word phrases already used twice are banned.

| | Version 1 | Version 2 |
|---|---|---|
| Repeated 3-word phrases per 1,000 words | 43.1 | 22.0 |
| Share of repeated 4-word phrases | 4.0% | 1.4% |
| Lexical diversity (MATTR, 200-word window) | 0.673 | 0.669 |
| Plot coherence (manual review) | better | worse: too many new objects, premise changed |
| Character consistency in images | better | mixed |

**Finding:** stricter prompting roughly halved repetition, but the small model filled the gap with new random elements and the plot became less coherent. Better automatic metrics didn't mean a better story, so Version 1 is kept as the main result.

---

## Limitations

- A 3B model keeps style and tense well but loses long-range plot consistency: repeated arguments, unresolved plot threads, abilities that appear without setup.
- When two characters share one image, SDXL-Turbo sometimes merges or duplicates them, and story elements such as the sea creatures can be missing.
- Gender guessing for the image prompts is heuristic and can fail; the manual override fixes it.
- Only English input is supported, with fantasy and horror genres.

## Future work

- A larger language model, or a story-level revision pass that checks the whole plot.
- Image models with character reference control (e.g. IP-Adapter) for stronger visual consistency.
- Automatic image–text evaluation (e.g. CLIP score) and a small human rating study.
- Support for Armenian input and output.

---

## Repository contents

| File | Description |
|---|---|
| `illustrated_story_generator.ipynb` | Main notebook (Version 1) |
| `illustrated_story_generator_v2.ipynb` | Notebook with anti-repetition prompting (Version 2) |
| `illustrated_story_v1.pdf` | Generated illustrated story, Version 1 |
| `illustrated_story_v2.pdf` | Generated illustrated story, Version 2 |
| `README.md` | This file |

---

## References

1. Hugging Face Transformers Documentation
2. Hugging Face Diffusers Documentation
3. A. Vaswani et al., "Attention Is All You Need," 2017
4. R. Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models," 2022
5. PyTorch Documentation
6. A. Sauer et al., "Adversarial Diffusion Distillation" (SDXL-Turbo), 2023
7. A. Fan, M. Lewis, Y. Dauphin, "Hierarchical Neural Story Generation" (WritingPrompts dataset), 2018
