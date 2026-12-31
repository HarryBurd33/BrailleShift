# Data, attribution and release scope

## Bristol

Benjamin Ward-Cherrier, Tianyi Liu and Hemma Philamore (2026). *Encoding Tactile Stimuli for Braille Recognition with Organoids*. University of Bristol. [Dataset DOI](https://doi.org/10.5523/bris.19qmlywobvl3u22pzo67z3bc6l) · [Catalogue](https://data.bris.ac.uk/data/dataset/19qmlywobvl3u22pzo67z3bc6l) · [Article](https://doi.org/10.3389/frai.2026.1800219).

Contains information licensed under the [Non-Commercial Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/). The source files are fetched separately. This educational research release keeps the source-derived information, including numerical results, traces, figures and the supplied report, under those non-commercial terms. Keep this notice and the attribution with any reuse. No endorsement is implied. Check the conditions before any commercial use.

## Independent sensor

Simon F. Müller-Cleve and Istituto Italiano di Tecnologia (2022). *Tactile Braille Letters Dataset*. [Zenodo 7050094](https://doi.org/10.5281/zenodo.7050094) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sample loader extracts the original numeric recordings and constructs arrays of labels and repetition indices. The iCub results include derived features for one example, discrete decisions, figures and summary statistics. They use the CC BY 4.0 source with attribution. The original data files are excluded. No affiliation or endorsement is implied.

The [26-letter decoding study](docs/decoding.md) uses the same 40 Hz source. Its extra decisions and summaries are derived from the tactile values. The CAD check compares the supplied digital designs with the Braille key.

Simon F. Müller-Cleve and Istituto Italiano di Tecnologia (2025). *Tactile Braille Letters Dataset V2*, version V2.1. [Zenodo 13841759](https://doi.org/10.5281/zenodo.13841759) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). BrailleShift derives supervised predictions and metrics from one supplied file for the [100 Hz replication](docs/replication.md). No original recordings are distributed. The comparative chart and interactive controls use both tactile sources. No endorsement is implied.

## Software and provenance

The [MIT license](LICENSE) applies to BrailleShift's original software only. This includes the Python, C, JavaScript and test code and the original software portions of the dashboard templates. Retain the copyright and permission notice with copies or substantial portions of that software. Dependencies retain their own licenses.

The MIT grant excludes the research prose, third-party materials, source data, derived numbers, tables, figures and reports. The [matched refits](docs/matched.md) and [frozen transfer](docs/frozen-transfer.md) use both IIT datasets. Keep their CC BY 4.0 credits. The combined dashboard contains Bristol-derived information. Preserve its attribution and non-commercial terms when distributing the combined file. Access to the software does not change those terms.

OpenAI Codex assisted with the analysis code, tests, independent numerical checks, figures and documentation. The repository contains no prior reanalysis code, live-tissue interface or private chat records.
