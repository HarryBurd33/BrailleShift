# Prior work and claim boundaries

This is a targeted comparison with close precedents. It does not establish priority across every paper, repository or unpublished project.

| Precedent | Established idea | Difference in BrailleShift |
|---|---|---|
| [Liu, Philamore & Ward-Cherrier, 2026, §§2.3 and 3.3](https://doi.org/10.3389/frai.2026.1800219) | Letter identity from encoded stimuli and responses, single and combined preparations, and synthetic corruption. The paper reports 82% and 83% clean accuracy for input and combined counts. | The target is a relation between dots on unseen letters. Those percentages are not baselines for this task. |
| [Mills, 2026, preprint v0.1.8](https://doi.org/10.5281/zenodo.22150332) | Frozen input and response classifiers, proposed key matching, quality control, the R51 issue, mixed channels, depth holdout, and the fixed-board limitation. | We compare representations without a required trial join. We test an explicit modulo-nine proxy, offset substitution and a different prediction target. |
| [Koh et al., ICML 2020](https://proceedings.mlr.press/v119/koh20a.html) | Models can predict supervised intermediate concepts before predicting an output. | The intermediate labels here are two physical dots. Software supplies a fixed Boolean rule. The [comparison](decoding.md) measures the consequences of that choice on unseen letters. |
| [Jenkinson, Conn & Tzemanaki, BioRob 2024](https://doi.org/10.1109/BioRob60516.2024.10719951) | Braille-tip uses a tactile sensor to detect Braille patterns and read characters. | Detecting dots separately has precedent. We analyze where dot predictions and direct rule predictions disagree on two other public recording sets. |
| [Bernardi et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC8451959/) | Generalization of linear readouts to held-out task conditions. | A complete four-variable Braille subset provides a specific held-out test. |
| [Song & Nam, MEA 2025, POS-C15, p. 183](https://repositum.tuwien.at/bitstream/20.500.12708/216715/2/Waltl%20Elisabeth%20-%202025-07-04%20-%20MEA%202025%2013th%20Meeting%20on%20Neural%20and%20Electrogenic...pdf#page=184) | Separate Boolean readouts from cultured neurons, including XOR and AND. Conference abstract. | These recordings came from a tactile classification study. We assign the dot-rule labels retrospectively. |
| [Xing et al., A benchmarking framework for organoid computing](https://pmc.ncbi.nlm.nih.gov/articles/PMC13769064/) | Controls include an array-only condition, shuffling and a digital comparison. | These Bristol tables lack a matching no-tissue control. An encoding baseline is a partial control. |
| [Vaishampayan, ISIT 2019, §IV](https://arxiv.org/abs/1902.05531) | Sequential bit communication can settle a linear threshold before all bits arrive. | The replay shares three streams across two integer heads. It compares training-optimized static schedules and a greedy adaptive policy against a finite lower bound. |
| [Müller-Cleve et al., 2022, §2.1](https://doi.org/10.3389/fnins.2022.951164) | Independent tactile Braille measurements from an iCub fingertip. | The [iCub test](icub.md) transfers the hypothesis that relative timing aids readout, then refits the weights on 3,200 scans. |

The [second fingertip study](replication.md) repeats the ten-letter comparison on [V2.1](https://doi.org/10.5281/zenodo.13841759). Both studies show a ranking reversal between ordinary and balanced accuracy. The intended contribution is the specified comparison and evidence about these failure cases. The individual classifiers, Boolean operations and metrics are established techniques.

The distinction between a route and a changing network matters. [Conditional computation](https://arxiv.org/abs/1701.06538) already selects different parts of a fixed model at inference. Here the data-access order changes. No weight, trained topology or biological connection changes in this software.

The [Iowa Department for the Blind](https://blind.iowa.gov/resources-support/how-read-and-write-braille) provides the six-dot key. All percentages reported for BrailleShift come from the included analysis. No raw study data are bundled.
