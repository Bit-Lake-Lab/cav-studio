# Sample data for a small language model

Text to train and try a small LLM in CavStudio, in Spanish and English. Every
file here is either in the public domain or written by the scripts in
`tools/` (deterministic: running them again writes the same bytes).

| Folder | What | Size | Dataset in CavStudio |
|---|---|---|---|
| `stories/es/cuentos.txt`, `stories/en/stories.txt` | 4,000 short stories per language, one per paragraph, small vocabulary and a regular shape (someone, a problem, a friend, a solution, a lesson) | 2 MB each | kind **text**, split **paragraphs** |
| `books/es/`, `books/en/` | Nine public-domain books (list below) | 4.9 MB | kind **text**, split **paragraphs** (or **document**, one record per book) |
| `sft/es.jsonl`, `sft/en.jsonl` | ~1,000 question/answer pairs per language with one right answer each: sums and differences, capitals, opposites, the next day or month | 60 KB each | kind **pairs** (`a` = question, `b` = answer) |

## Why stories first

A model of a few million parameters trained on a few megabytes of 19th-century
prose learns spelling and some common words, not much more. The same model
trained on simple stories writes grammatical, coherent paragraphs within
minutes: that is the result of TinyStories (Eldan & Li, 2023), whose idea
`tools/make_stories.py` follows on a much smaller scale. Start with the
stories, then try the books to see the difference, then fine-tune on the pairs.

## Try it

1. **Data → New dataset**: kind *text*, source *folder* `samples/llm/stories/es`
   (or upload `cuentos.txt`), split *paragraphs*. 10 % of the records are held
   out for evaluation.
2. **Architectures → Template**: family *LLM*, e.g. *Llama tiny* (RMSNorm,
   RoPE, grouped-query attention, SwiGLU). Use it as it is.
3. **Runs → New run** with the *quick* preset (byte-level BPE tokenizer of up
   to 4,096 tokens, windows of 128 tokens, 12 rounds of 40 steps). On the
   stories the tokenizer stops at about 1,100 tokens: every word is already a
   single token, and a merge needs a pair seen at least twice. Engine *auto*:
   an instance with a GPU (CUDA, ROCm or Apple MPS through PyTorch) trains on
   it, the others on CPU.
4. Watch the held-out loss and the perplexity fall; then open the
   **Playground** and continue a prompt such as `Había una vez una tortuga`.
5. **Fine-tuning**: create a *pairs* dataset from `sft/es.jsonl`, then fork the
   best round of the run onto it: the model learns to answer
   `¿Cuál es la capital de Perú?` with `La capital de Perú es Lima.` To get
   the answers letter for letter, set the recipe's outer step to plain
   averaging (outer lr 1, momentum 0): the Nesterov momentum of the presets
   keeps nudging the weights after they have memorized, and can change a
   letter.

## Regenerate or make more

```sh
python3 samples/llm/tools/make_stories.py                 # the files here
python3 samples/llm/tools/make_stories.py --count 100000 --out /tmp/stories   # ~50 MB per language
python3 samples/llm/tools/make_sft.py
python3 samples/llm/tools/fetch_books.py                  # downloads and strips the books again
```

## Books

From Project Gutenberg, with the edition's header, footer, transcriber notes
and illustration captions removed (`tools/fetch_books.py`); what remains is the
public-domain text of each work.

| File | Author (died) | Work |
|---|---|---|
| `es/cervantes-don-quijote.txt` | Miguel de Cervantes (1616) | *Don Quijote* |
| `es/quiroga-cuentos-de-amor-de-locura-y-de-muerte.txt` | Horacio Quiroga (1937) | *Cuentos de amor de locura y de muerte* (1917) |
| `es/galdos-marianela.txt` | Benito Pérez Galdós (1920) | *Marianela* (1878) |
| `es/becquer-obras-escogidas.txt` | Gustavo Adolfo Bécquer (1870) | *Obras escogidas* (1912 edition) |
| `es/pardo-bazan-cuentos-de-amor.txt` | Emilia Pardo Bazán (1921) | *Cuentos de amor* |
| `es/dario-azul.txt` | Rubén Darío (1916) | *Azul...* |
| `en/carroll-alice-in-wonderland.txt` | Lewis Carroll (1898) | *Alice's Adventures in Wonderland* |
| `en/grimm-fairy-tales.txt` | Jacob and Wilhelm Grimm (1863, 1859) | *Grimms' Fairy Tales* (tr. Edgar Taylor and Marian Edwardes) |
| `en/doyle-adventures-of-sherlock-holmes.txt` | Arthur Conan Doyle (1930) | *The Adventures of Sherlock Holmes* |
