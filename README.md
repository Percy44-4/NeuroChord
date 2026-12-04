# 🧠 NeuroChord

**NeuroChord** is a neural–visual transfer framework for cross-subject brain-to-image retrieval from zero calibration to source-free few-shot personalization. It decouples per-layer visual compression into a reusable hierarchical visual memory, initializes low-rank neural adapters from pre-learned bases via a single forward pass, and alternates visual query customization with neural relational transfer to preserve unseen-concept semantic geometry on EEG and MEG.

## 🧩 Overview

![NeuroChord system architecture](assets/framework.png)

*Hierarchical visual memory, few-shot neural adapter initialization, and neuro–visual reciprocal calibration for zero-calibration and source-free personalized retrieval.*

## 📊 Results

### Zero-Calibration Inter-Subject Retrieval on THINGS-EEG

<table>
  <thead>
    <tr><th rowspan="2" align="left">Method</th><th colspan="2" align="center">S1</th><th colspan="2" align="center">S2</th><th colspan="2" align="center">S3</th><th colspan="2" align="center">S4</th><th colspan="2" align="center">S5</th><th colspan="2" align="center">S6</th><th colspan="2" align="center">S7</th><th colspan="2" align="center">S8</th><th colspan="2" align="center">S9</th><th colspan="2" align="center">S10</th><th colspan="2" align="center">Avg</th></tr>
    <tr><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th></tr>
  </thead>
  <tbody>
    <tr><th align="left">BraVL</th><td align="center">2.3</td><td align="center">8.0</td><td align="center">1.5</td><td align="center">6.3</td><td align="center">1.4</td><td align="center">5.9</td><td align="center">1.7</td><td align="center">6.7</td><td align="center">1.5</td><td align="center">5.6</td><td align="center">1.8</td><td align="center">7.2</td><td align="center">2.1</td><td align="center">8.1</td><td align="center">2.2</td><td align="center">7.6</td><td align="center">1.6</td><td align="center">6.4</td><td align="center">2.3</td><td align="center">8.5</td><td align="center">1.8</td><td align="center">7.0</td></tr>
    <tr><th align="left">NICE</th><td align="center">7.6</td><td align="center">22.8</td><td align="center">5.9</td><td align="center">20.5</td><td align="center">6.0</td><td align="center">22.3</td><td align="center">6.3</td><td align="center">20.7</td><td align="center">4.4</td><td align="center">18.3</td><td align="center">5.6</td><td align="center">22.2</td><td align="center">5.6</td><td align="center">19.7</td><td align="center">6.3</td><td align="center">22.0</td><td align="center">5.7</td><td align="center">17.6</td><td align="center">8.4</td><td align="center">28.3</td><td align="center">6.2</td><td align="center">21.4</td></tr>
    <tr><th align="left">ATM</th><td align="center">10.5</td><td align="center">26.8</td><td align="center">7.1</td><td align="center">24.8</td><td align="center">11.9</td><td align="center">33.8</td><td align="center">14.7</td><td align="center">39.4</td><td align="center">7.0</td><td align="center">23.9</td><td align="center">11.1</td><td align="center">35.8</td><td align="center">16.1</td><td align="center">43.5</td><td align="center">15.0</td><td align="center">40.3</td><td align="center">4.9</td><td align="center">22.7</td><td align="center">20.5</td><td align="center">46.5</td><td align="center">11.9</td><td align="center">33.8</td></tr>
    <tr><th align="left">UBP</th><td align="center">11.5</td><td align="center">29.7</td><td align="center">15.5</td><td align="center">40.0</td><td align="center">9.8</td><td align="center">27.0</td><td align="center">13.0</td><td align="center">32.3</td><td align="center">8.8</td><td align="center">33.8</td><td align="center">11.7</td><td align="center">31.0</td><td align="center">10.2</td><td align="center">23.8</td><td align="center">12.2</td><td align="center">32.2</td><td align="center">15.5</td><td align="center">40.5</td><td align="center">16.0</td><td align="center">43.5</td><td align="center">12.4</td><td align="center">33.4</td></tr>
    <tr><th align="left">NeuroBridge</th><td align="center">23.2</td><td align="center">52.4</td><td align="center">21.2</td><td align="center">49.3</td><td align="center">13.2</td><td align="center">36.5</td><td align="center">17.0</td><td align="center">45.3</td><td align="center">14.5</td><td align="center">37.7</td><td align="center">25.0</td><td align="center">55.0</td><td align="center">15.3</td><td align="center">45.1</td><td align="center">20.1</td><td align="center">44.9</td><td align="center">13.7</td><td align="center">36.5</td><td align="center">27.2</td><td align="center">56.3</td><td align="center">19.0</td><td align="center">45.9</td></tr>
    <tr><th align="left">HyFI</th><td align="center">16.2</td><td align="center">35.8</td><td align="center">20.0</td><td align="center">47.7</td><td align="center">7.5</td><td align="center">26.7</td><td align="center">18.8</td><td align="center">41.3</td><td align="center">9.7</td><td align="center">27.5</td><td align="center">15.5</td><td align="center">33.8</td><td align="center">11.0</td><td align="center">34.5</td><td align="center">13.2</td><td align="center">30.3</td><td align="center">13.3</td><td align="center">38.8</td><td align="center">25.3</td><td align="center">55.7</td><td align="center">15.1</td><td align="center">37.2</td></tr>
    <tr><th align="left">Shallow&nbsp;Alignment</th><td align="center">24.6</td><td align="center">54.7</td><td align="center">31.3</td><td align="center">61.5</td><td align="center">11.4</td><td align="center">31.1</td><td align="center">19.9</td><td align="center">48.8</td><td align="center">19.0</td><td align="center">45.5</td><td align="center">24.1</td><td align="center">49.8</td><td align="center">18.6</td><td align="center">51.6</td><td align="center">17.6</td><td align="center">46.7</td><td align="center">23.3</td><td align="center">54.9</td><td align="center">34.6</td><td align="center">63.2</td><td align="center">22.4</td><td align="center">50.8</td></tr>
    <tr><th align="left">SAMGA</th><td align="center">36.3</td><td align="center">69.8</td><td align="center">42.2</td><td align="center">71.7</td><td align="center">24.7</td><td align="center">50.7</td><td align="center">34.0</td><td align="center">66.7</td><td align="center">30.0</td><td align="center">64.3</td><td align="center">35.2</td><td align="center">67.7</td><td align="center">35.1</td><td align="center">61.0</td><td align="center">28.7</td><td align="center">59.5</td><td align="center">28.1</td><td align="center">57.0</td><td align="center">49.6</td><td align="center">79.4</td><td align="center">34.4</td><td align="center">64.8</td></tr>
    <tr><th align="left"><strong>NeuroChord&nbsp;(Ours)</strong></th><td align="center"><strong>42.6</strong></td><td align="center"><strong>76.1</strong></td><td align="center"><strong>47.8</strong></td><td align="center"><strong>77.3</strong></td><td align="center"><strong>32.5</strong></td><td align="center"><strong>60.6</strong></td><td align="center"><strong>41.4</strong></td><td align="center"><strong>73.9</strong></td><td align="center"><strong>36.8</strong></td><td align="center"><strong>70.2</strong></td><td align="center"><strong>41.6</strong></td><td align="center"><strong>74.0</strong></td><td align="center"><strong>36.0</strong></td><td align="center"><strong>62.3</strong></td><td align="center"><strong>36.1</strong></td><td align="center"><strong>68.8</strong></td><td align="center"><strong>34.1</strong></td><td align="center"><strong>65.4</strong></td><td align="center"><strong>53.1</strong></td><td align="center"><strong>81.4</strong></td><td align="center"><strong>40.2</strong></td><td align="center"><strong>71.0</strong></td></tr>
  </tbody>
</table>

*Table 1. Inter-subject zero-calibration 200-way image retrieval on THINGS-EEG (leave-one-subject-out, M = 0). S1–S10 denote Subjects 1–10 and Avg is the 10-subject mean; accuracy is reported in % (higher is better) with best values in bold.*

### Zero-Calibration Inter-Subject Retrieval on THINGS-MEG

<table>
  <thead>
    <tr><th rowspan="2" align="left">Method</th><th colspan="2" align="center">S1</th><th colspan="2" align="center">S2</th><th colspan="2" align="center">S3</th><th colspan="2" align="center">S4</th><th colspan="2" align="center">Avg</th></tr>
    <tr><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th><th align="center">Top&#8209;1</th><th align="center">Top&#8209;5</th></tr>
  </thead>
  <tbody>
    <tr><th align="left">UBP</th><td align="center">2.0</td><td align="center">5.7</td><td align="center">1.5</td><td align="center">17.2</td><td align="center">2.7</td><td align="center">10.5</td><td align="center">2.5</td><td align="center">8.0</td><td align="center">2.2</td><td align="center">10.4</td></tr>
    <tr><th align="left">NeuroBridge</th><td align="center">4.3</td><td align="center">13.1</td><td align="center">3.6</td><td align="center">15.6</td><td align="center">3.0</td><td align="center">11.2</td><td align="center">2.5</td><td align="center">11.3</td><td align="center">3.4</td><td align="center">12.8</td></tr>
    <tr><th align="left">HyFI</th><td align="center">2.7</td><td align="center">6.0</td><td align="center">4.3</td><td align="center">17.0</td><td align="center">3.5</td><td align="center">12.5</td><td align="center">1.0</td><td align="center">7.6</td><td align="center">2.9</td><td align="center">10.8</td></tr>
    <tr><th align="left">Shallow&nbsp;Alignment</th><td align="center">1.4</td><td align="center">8.7</td><td align="center">6.7</td><td align="center">18.2</td><td align="center">5.6</td><td align="center">18.5</td><td align="center">1.7</td><td align="center">7.6</td><td align="center">3.8</td><td align="center">13.3</td></tr>
    <tr><th align="left">SAMGA</th><td align="center">5.6</td><td align="center">13.5</td><td align="center">9.0</td><td align="center">23.7</td><td align="center">6.3</td><td align="center">21.5</td><td align="center">3.7</td><td align="center">7.6</td><td align="center">6.1</td><td align="center">16.6</td></tr>
    <tr><th align="left"><strong>NeuroChord&nbsp;(Ours)</strong></th><td align="center"><strong>10.2</strong></td><td align="center"><strong>22.2</strong></td><td align="center"><strong>14.5</strong></td><td align="center"><strong>33.3</strong></td><td align="center"><strong>11.8</strong></td><td align="center"><strong>31.6</strong></td><td align="center"><strong>7.9</strong></td><td align="center"><strong>15.7</strong></td><td align="center"><strong>11.1</strong></td><td align="center"><strong>25.7</strong></td></tr>
  </tbody>
</table>

*Table 4. Inter-subject zero-calibration 200-way image retrieval on THINGS-MEG (leave-one-subject-out, M = 0). S1–S4 denote Subjects 1–4 and Avg is the 4-subject mean; accuracy is reported in % (higher is better) with best values in bold.*

### Source-Free Few-Shot Personalization

<table>
  <thead>
    <tr><th rowspan="2" align="left">Support&nbsp;pairs&nbsp;(<i>M</i>)</th><th colspan="2" align="center">THINGS&#8209;EEG</th><th colspan="2" align="center">THINGS&#8209;MEG</th></tr>
    <tr><th align="center">Top&#8209;1&nbsp;(%)&nbsp;↑</th><th align="center">Top&#8209;5&nbsp;(%)&nbsp;↑</th><th align="center">Top&#8209;1&nbsp;(%)&nbsp;↑</th><th align="center">Top&#8209;5&nbsp;(%)&nbsp;↑</th></tr>
  </thead>
  <tbody>
    <tr><th align="left">0</th><td align="center">40.2</td><td align="center">71.0</td><td align="center">11.1</td><td align="center">25.7</td></tr>
    <tr><th align="left">8</th><td align="center">40.7</td><td align="center">71.4</td><td align="center">11.5</td><td align="center">26.4</td></tr>
    <tr><th align="left">16</th><td align="center">42.0</td><td align="center">72.9</td><td align="center">12.9</td><td align="center">29.4</td></tr>
    <tr><th align="left">32</th><td align="center">45.1</td><td align="center">75.6</td><td align="center">15.9</td><td align="center">34.6</td></tr>
    <tr><th align="left">64</th><td align="center">48.9</td><td align="center">79.2</td><td align="center">20.8</td><td align="center">42.3</td></tr>
    <tr><th align="left">128</th><td align="center">52.5</td><td align="center">82.1</td><td align="center">27.1</td><td align="center">51.2</td></tr>
    <tr><th align="left">256</th><td align="center"><strong>56.0</strong></td><td align="center"><strong>84.6</strong></td><td align="center"><strong>33.0</strong></td><td align="center"><strong>59.0</strong></td></tr>
  </tbody>
</table>

*Table 5. Source-free inter-subject few-shot personalization on THINGS-EEG (10-subject mean) and THINGS-MEG (4-subject mean) under the 200-way unseen-concept retrieval setting. M denotes the number of single-trial target-subject neural–image support pairs (M = 0 denotes zero calibration); accuracy is reported in % with best values in bold.*

### Semantic Geometry of Unseen Concepts

![Semantic structure of unseen test concepts on THINGS-EEG](assets/semantic_geometry.png)

*Figure 3. Pairwise cosine similarities of EEG representations across the 200 unseen test concepts on THINGS-EEG (leave-one-subject-out, M = 64, diagonal excluded) and category-level means across five categories (animal, food, vehicle, tool, others), showing positive intra-category cohesion (0.034 to 0.095) and negative inter-category separation (-0.067 to -0.036).*

### Qualitative Top-5 Retrieval Examples

<p align="center"><img src="assets/results.png" alt="Qualitative top-5 image retrieval examples on THINGS-EEG" width="760"></p>

*Top-5 zero-shot image retrieval on THINGS-EEG (200 unseen concepts). Each row shows the stimulus image (Seen) followed by the top-5 candidates ranked by cosine similarity.*

## 🔗 Datasets

- **THINGS-EEG:** [Raw EEG](https://plus.figshare.com/articles/dataset/A_large_and_rich_EEG_dataset_for_modeling_human_visual_object_recognition/18470912) · [Preprocessed data & stimuli](https://osf.io/3jk45/)
- **THINGS-MEG:** [Raw MEG](https://openneuro.org/datasets/ds004212) · [Preprocessed data](https://doi.org/10.25452/figshare.plus.c.6161151)
- **THINGS:** [Stimulus image database](https://osf.io/jum2f/) · [Project portal](https://things-initiative.org/)
