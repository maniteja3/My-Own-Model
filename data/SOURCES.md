# Dataset source and usage

The starter dataset is **Alice's Adventures in Wonderland** by Lewis Carroll,
downloaded as plain text from Project Gutenberg eBook 11:

- Source page: <https://www.gutenberg.org/ebooks/11>
- Plain-text download: <https://www.gutenberg.org/cache/epub/11/pg11.txt>
- Rights note: Project Gutenberg identifies this eBook as public domain in
  the USA. Its text warns users outside the USA to check their local laws
  before using it.

The preparation script keeps the source file in `data/raw/` and removes the
Project Gutenberg header and footer from the processed training text. Keep
this source citation with the dataset. Project Gutenberg's eBook includes its
license notice; consult that notice and the laws applicable to your location
before redistributing any copy.

## Country-capital reference facts

`data/knowledge/country_capitals.json` is a local snapshot of Wikidata
structured data. The facts use Wikidata's country capital (P36) property and
include only countries with exactly one listed capital in the snapshot.
Countries with multiple listed capitals are omitted so HELIOS does not
silently choose one. Wikidata structured data is released under CC0 1.0:
<https://www.wikidata.org/wiki/Wikidata:Licensing>.

Each retrieved answer cites the relevant country item, for example
<https://www.wikidata.org/wiki/Q668> for India. This small reference dataset
does not cover every factual question; questions it cannot answer continue to
the educational language model and should not be treated as verified.

## Multilingual training text

The initial multilingual corpus is prepared from Tatoeba's **Detailed
Sentences** export, which includes sentence IDs and contributor usernames.
Tatoeba states that its data files are released under CC BY 2.0 FR. Keep the
generated `attributions.jsonl` manifest with the processed data and retain
appropriate contributor attribution when redistributing data or models.
Review the current terms and license at
<https://tatoeba.org/en/downloads> before each new use.

The initial target set is English, Hindi, Spanish, French, Arabic, Bengali,
Mandarin Chinese, Portuguese, Russian, Japanese, and Telugu. Mandarin entries
may contain both simplified and traditional characters. The preparation
script keeps a deterministic, balanced sample and skips entries without
contributor attribution. This corpus is a learning resource, not evidence
that the small HELIOS model will be fluent in these languages.
