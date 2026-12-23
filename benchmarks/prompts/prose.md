# Prose Benchmark Prompts

Full prompt sets by context length (Qwen3.8-27B tokenizer, exact token counts including chat template and fixed-width anti-cache salt, zero text repetition):

- **[1K (`1,024` tokens)](prose/1k.md)**
- **[4K (`4,096` tokens)](prose/4k.md)**
- **[8K (`8,192` tokens)](prose/8k.md)**
- **[16K (`16,384` tokens)](prose/16k.md)**

Generated reproducibly by [`benchmarks/build_corpus.py`](../build_corpus.py). Each case keeps the same task across all four context lengths while extending the contiguous excerpt from the source document.

## Cases

### 1. Charles Darwin - On the Origin of Species (1859)

- **License**: `Public Domain`
- **Source**: https://www.gutenberg.org/cache/epub/1228/pg1228.txt
- **Task**: Summarize the core empirical argument developed in this excerpt of *On the Origin of Species*. Identify the main analogies Darwin relies on, evaluate which counter-objections he anticipates, and note any gaps in his evidence.

### 2. John Stuart Mill - On Liberty (1859)

- **License**: `Public Domain`
- **Source**: https://www.gutenberg.org/cache/epub/34901/pg34901.txt
- **Task**: Analyze John Stuart Mill's line of reasoning in this excerpt of *On Liberty*. Contrast the boundary he draws between individual autonomy and social authority, and examine the specific tensions or exceptions visible in the passage.

### 3. Mary Shelley - Frankenstein (1818)

- **License**: `Public Domain`
- **Source**: https://www.gutenberg.org/cache/epub/84/pg84.txt
- **Task**: Write a close reading of this excerpt from *Frankenstein*. Explain how the narrative perspective, tone, and recurring imagery shape the reader's view of ambition, isolation, and moral responsibility.

### 4. Marcus Aurelius - Meditations (tr. George Long)

- **License**: `Public Domain`
- **Source**: https://www.gutenberg.org/cache/epub/2680/pg2680.txt
- **Task**: Synthesize the main Stoic principles and practical mental exercises appearing in this excerpt of *Meditations*. Group them into themes (e.g., duty, judgment, impermanence) and cite concrete ideas from the text.

### 5. Hamilton, Madison, Jay - The Federalist Papers (1788)

- **License**: `Public Domain`
- **Source**: https://www.gutenberg.org/cache/epub/1404/pg1404.txt
- **Task**: Examine the institutional and political arguments advanced in this excerpt of *The Federalist Papers*. Detail the failure modes of confederation or faction the authors warn against and how their proposed design addresses them.

### 6. Albert Einstein - Relativity: The Special and General Theory (1916)

- **License**: `Public Domain`
- **Source**: https://www.gutenberg.org/cache/epub/30155/pg30155.txt
- **Task**: Trace the pedagogical sequence Einstein uses in this excerpt to motivate relativity from classical mechanics. Explain each thought experiment shown and show exactly which classical assumption each one overturns.

### 7. Adam Smith - The Wealth of Nations (1776)

- **License**: `Public Domain`
- **Source**: https://www.gutenberg.org/cache/epub/3300/pg3300.txt
- **Task**: Reconstruct Adam Smith's economic reasoning in this excerpt of *The Wealth of Nations*. Explain the mechanisms linking specialization, market extent, price formation, or wages as presented here, and critique one simplifying assumption.

### 8. Alexis de Tocqueville - Democracy in America (1835)

- **License**: `Public Domain`
- **Source**: https://www.gutenberg.org/cache/epub/815/pg815.txt
- **Task**: Analyze Tocqueville's sociological and constitutional observations in this excerpt of *Democracy in America*. Identify the structural forces he sees sustaining or threatening democratic institutions in the text.
