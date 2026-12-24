# Illustrated Story Generator with Generative AI

**NLP Course Project**

A system that automatically writes a short illustrated story from a few user inputs (theme, genre, characters and their appearance, setting, point of view). A language model writes the story, an anime image model draws one picture per scene in the style of the author's own reference drawing, and the program lays out text and pictures as a PDF book.

Everything runs for free in Google Colab on a T4 GPU, using open models from Hugging Face. No model is fine-tuned: behaviour is controlled with prompting, retrieval (RAG) and reference images (IP-Adapter).

## Task objectives

The course assignment asked for:

1. A system that automatically creates illustrated stories using generative AI.
2. A study of generative text and image models, and the system requirements.
3. Processing of user parameters: theme, genre, characters and other settings.
4. Automatic generation of the story structure, plot, characters and scenes with a language model.
5. Automatic creation of text prompts from the scenes, and image generation from those prompts.
6. Combining the generated text and images into illustrated story pages.
7. Conclusions.

## How it works

```
User input (theme, genre, setting, POV, characters + appearance)
        │
        ▼
1. Parameter handling ── validation, text cleaning, keyword extraction (regex + NLTK)
        │
        ▼
2. Retrieval (RAG) ───── 2 similar human-written stories from WritingPrompts
        │                 (all-MiniLM-L6-v2 embeddings + FAISS), used as style examples only
        ▼
3. Character profiles ── LLM writes name, role, personality; the user's appearance text always wins
        │
        ▼
4. Outline ───────────── LLM writes a title + one summary per scene (structure rules, no new named characters)
        │
        ▼
5. Scene writing ─────── LLM writes each scene with story memory and phrase blocking;
        │                 NLTK checks tense and point of view, a stricter retry is made if a scene drifts
        ▼
6. Scene → image prompt  LLM writes one visual sentence per scene (composition rules); names are
        │                 replaced with visual descriptors (e.g. "male elf (long silver hair, ...)");
        │                 Danbooru tags (1girl, 1boy) are added; prompt fitted to the 77-token CLIP limit
        ▼
7. Image generation ──── Animagine XL 4.0 + IP-Adapter (style from the author's drawing,
        │                 character reference only in single-character images)
        ▼
8. Page layout ───────── one scene per page: image + text → illustrated_story.pdf
```

## Part 1: Text

- **Parameter handling.** The `StoryParameterHandler` class checks every input (allowed genres and settings, 1–3 characters with unique names, 500–2000 words, 3–6 scenes), cleans the text with regular expressions and extracts up to 8 keywords with NLTK tokenization and stopword removal.
- **RAG.** The first 5,000 stories of the WritingPrompts dataset are loaded in streaming mode and cleaned (`[WP]` tags and `<newline>` markers removed, very short or long entries skipped), leaving 4,143. Each story prompt is embedded with all-MiniLM-L6-v2 (384-dimensional, normalised vectors) and stored in a FAISS `IndexFlatIP` index in memory, so inner product equals cosine similarity. For a new story, the query "theme. genre, setting" retrieves the 15 nearest prompts, and the first 2 mostly past-tense stories (present-tense share ≤ 0.3) are used. Their first 200 words are shown to the LLM as style references only. The copy overlap (shared 6-word phrases) is measured to make sure the model doesn't copy them.
- **Generation.** Qwen2.5-3B-Instruct creates character profiles, an outline and then each scene. All LLM calls go through one `chat()` function (chat template, fixed seed, top-p 0.9, repetition penalty 1.05). The token budget per scene is `1.5 × words_per_scene + 40`, with 150 extra tokens for the final scene.
- **Story memory.** After each scene the LLM writes a two-line summary plus an `Open:` line with unresolved threads. Later scenes receive all summaries, and the final scene must close the open threads and fulfil the story idea.
- **Phrase blocking.** Before each scene, 4-word phrases already used twice (max 25) and every 6-word span of earlier scenes (max 300) are turned into token sequences and blocked with `bad_words_ids`. Phrases made almost only of stopwords, or containing character names, are skipped.
- **Quality checks (NLTK).** Part-of-speech tagging measures the share of present-tense verbs ρ = (VBP + VBZ) / (VBD + VBP + VBZ) in the narration (dialogue removed), and pronoun counting detects point-of-view drift. If ρ > 0.3 or the point of view drifts, the scene is regenerated with a stricter prompt and the better version is kept. Repeated sentences are removed and cut-off sentences are trimmed.

## Part 2: Images and pages

- **Visual descriptions.** The LLM describes the single most visual moment of each scene in one sentence (max 25 words) under composition rules: one character by default, calm simple poses, no crowds or fighting, monsters only as silhouettes. If it fails, a fallback picks the sentence with the most nouns and adjectives (POS tagging).
- **Character descriptors.** The image model doesn't know who "Mira" is, so names are replaced with descriptions built from the user's appearance text. Gender, age group and kind (elf, wizard, knight, …) are guessed with heuristic rules; gender-neutral kinds get an explicit gender ("male elf"). A manual override (`GENDER_OVERRIDE`) is available.
- **Prompt.** Head (Danbooru subject tags + `retro anime, 1990s (style), cel shading, flat color`) + scene description + tail (setting, genre, quality tags). Only the middle part is shortened to fit the 77-token CLIP limit. A shared negative prompt removes low quality, bad hands, text and watermarks.
- **Images.** Animagine XL 4.0 (an anime SDXL latent diffusion model) generates 1024×1024 images in 25 steps with the Euler Ancestral scheduler, guidance scale 5.0, and seed 1234 + scene number (fp16, about 30 seconds per image on a T4).
- **IP-Adapter (reference images).** Two IP-Adapter Plus SDXL adapters (ViT-H image encoder) are loaded when reference drawings are present:
  - **Style adapter:** the author's drawings from `style_refs/`, applied with InstantStyle scaling (only the style block of the UNet), so line work, flat colours and shading are copied but the drawn subject is not. Strength `STYLE_STRENGTH = 0.5` (0.8 copied the background and face too).
  - **Character adapter:** a front-view drawing per character (`CHARACTER_REFS`, strength 0.45), used **only in single-character images**, because IP-Adapter affects the whole picture and would push one character's look onto the other.
- **Layout.** fpdf2 builds an A4 PDF with the title, one 100×100 mm image and the text of one scene per page.
- **Gradio demo.** A web form runs the whole pipeline and returns the story, an image gallery, the PDF and the evaluation metrics.

## Models and libraries

| Component | Used |
| --- | --- |
| Language model | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (Transformer, fp16) |
| Image model | [cagliostrolab/animagine-xl-4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0) (SDXL latent diffusion, fp16) |
| Reference images | [h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter), IP-Adapter Plus SDXL (ViT-H), 2 adapters |
| Sentence embeddings | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Vector search | FAISS (`IndexFlatIP`, exact cosine search) |
| Retrieval dataset | [euclaise/writingprompts](https://huggingface.co/datasets/euclaise/writingprompts) |
| Libraries | transformers, diffusers, accelerate, torch, nltk, sentence-transformers, faiss-cpu, datasets, fpdf2, gradio |
| Hardware | Google Colab free tier, NVIDIA T4 GPU (16 GB) |

The language model (about 6 GB) and the image model (about 7 GB plus adapters) don't fit on the T4 together, so the LLM is freed before the image model is loaded.

## How to run

1. Open the notebook in Google Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. Fill in the form in **Step 8**: theme, genre, setting, point of view, word count, number of scenes and 1–3 characters (with optional appearance).
4. Runtime → **Run all**.
5. Step 1 installs only the missing libraries and then shows a **Choose Files** button: select your style drawing (it is copied to `style_refs/` and `char_refs/mira.png`). A file with "lio" in its name is used only as Lio's character reference. Colab deletes uploads when the runtime restarts, so upload again in every new session. Without drawings everything still runs, just without IP-Adapter.
6. Check the output line `Style references: N | character references: [...]` to confirm the drawings were found.
7. The PDF `illustrated_story.pdf` is downloaded at the end. `story_result.json` and `image_prompts.json` hold the full text, statistics, prompts and settings.
8. Optional: the last cell starts a Gradio web demo with a public link.

A full run takes about 5–7 minutes after the models are downloaded; the first run takes longer.

## Supported options

| Parameter | Values |
| --- | --- |
| Genre | fantasy, horror |
| Setting | modern, medieval, isekai, cyberpunk, victorian |
| Point of view | first, second or third person (for 1st/2nd person, the first character is the narrator) |
| Characters | 1–3, unique names, optional appearance |
| Length | 500–2000 words, 3–6 scenes |

Part 2 settings: `STYLE_STRENGTH`, `CHAR_STRENGTH`, `CHARACTER_REFS`, `GENDER_OVERRIDE` (e.g. `{"Mira": "female", "Lio": "male"}`) and `LOW_VRAM` (CPU offloading if the GPU runs out of memory).

## Results

**Example input:** "A shy high school girl finds a lost elf boy in the city library who must return to his world before the shadow creatures following him reach the town", fantasy, modern, third person, 1000 words, 4 scenes, seed 42. Characters: Mira (16-year-old high school student; short wavy orange hair, green eyes, grey turtleneck sweater) and Lio (young elf prince lost in the human world; long silver hair, pointed ears, dark green cloak). The characters have different genders and contrasting colours so the image model does not mix them up.

**Output:** "The Shadow's Call", 4 scenes. No new named characters appear, the appearance matches the input, and objects stay consistent (the amulet found in scene 3 is used in scene 4). All scenes are in past tense and third person.

Comparison with the first version (SDXL-Turbo, no story memory or phrase blocking, lighthouse story with 1200 words target):

| Metric | First version | Final version |
| --- | --- | --- |
| Words (target) | 1680 (1200) | 1235 (1000) |
| Length overshoot | 40% | 23.5% |
| Words per scene | — | 245, 272, 309, 409 |
| Sentences | 134 | 104 |
| Average sentence length | 12.5 words | 11.9 words |
| Lexical diversity (TTR) | 0.38 | 0.445 |
| Repeated trigrams | 74 | 36 |
| Present-tense share ρ per scene | 0.0, 0.0, 0.087, 0.0 | 0.0, 0.05, 0.029, 0.0 |
| Point-of-view drift | none | none |

The two stories use different inputs and target lengths, so the comparison shows the trend rather than an exact difference. Story memory and phrase blocking halved the repeated trigrams and raised lexical diversity.

**Images:** Animagine XL 4.0 gives a stable retro anime style (clean outlines, flat colours), while SDXL-Turbo switched between digital painting and anime. The cost is about 30 seconds per image instead of 3. With the author's drawing as style reference at strength 0.5, the pictures take on its line work and colours; in a single-character story the character reference keeps Mira's look the same on every page.

## Limitations

- The 3B model doesn't always respect the requested length, may not finish the story within the final scene, and can paraphrase blocked phrases (n-gram blocking stops only verbatim repetition).
- When two characters share one image, the diffusion model can attach features to the wrong character (e.g. Lio drawn as a girl, Mira with elf ears).
- IP-Adapter affects the whole image, so the character reference can't be used in two-character images, and a strong style reference also copies the drawing's background and subject.
- Gender guessing for image prompts is heuristic and can fail; the manual override fixes it.
- Only English input and output; fantasy and horror genres.
- The two models must be loaded one after another on the T4, so one story takes 5–7 minutes.

## Future work

- A larger language model (e.g. a 4-bit 7B model) or a story-level revision pass.
- Detecting paraphrased repetition with sentence-embedding similarity (Sentence-BERT), not only n-grams.
- Regional character references (IP-Adapter with masks or ControlNet), so each character keeps its own look in two-character images.
- Style reference drawings with characters of different genders.
- Automatic image–text evaluation (e.g. CLIP score) and a small human rating study.
- Support for Armenian input and output.

## Version history

- **v1:** base pipeline with SDXL-Turbo (512×512, 3 steps, one shared seed).
- **v2:** story memory, phrase blocking, Animagine XL 4.0 and IP-Adapter.
- **v3:** the user's appearance text used everywhere, no new named characters, 6-word blocking, "male elf" descriptors.
- **v3.1 (current):** character reference only in single-character images, one character per illustration by default, the final scene reminded of the story idea.

## Repository contents

| File | Description |
| --- | --- |
| `Illustrated_Story_Generator_v3_1.ipynb` | Main notebook (current version) |
| `illustrated_story.pdf` | Generated illustrated story ("The Shadow's Call") |
| `README.md` | This file |

## References

1. A. Vaswani et al., "Attention Is All You Need," 2017
2. R. Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models," 2022
3. D. Podell et al., "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis," 2023
4. A. Sauer et al., "Adversarial Diffusion Distillation" (SDXL-Turbo), 2023
5. H. Ye et al., "IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models," 2023
6. H. Wang et al., "InstantStyle: Free Lunch towards Style-Preserving in Text-to-Image Generation," 2024
7. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," 2020
8. N. Reimers, I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," 2019
9. J. Johnson, M. Douze, H. Jégou, "Billion-scale Similarity Search with GPUs" (FAISS), 2019
10. A. Fan, M. Lewis, Y. Dauphin, "Hierarchical Neural Story Generation" (WritingPrompts dataset), 2018
11. Qwen Team, "Qwen2.5 Technical Report," 2024
12. Cagliostro Research Lab, Animagine XL 4.0 model card, 2025
13. S. Bird, E. Klein, E. Loper, *Natural Language Processing with Python* (NLTK), 2009
14. Hugging Face Transformers and Diffusers documentation; PyTorch documentation
