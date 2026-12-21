---
layout: post
title: "Quagmires in SFT-RL Post-Training: When High SFT Scores Mislead and What to Use Instead"
image: /quagmires.png
categories: research
featured: true
bibkey: kang2026quagmires
author: "Marin Vlastelica"
authors: Feiyang Kang, Michael Kuchnik, Karthik Padthe, Marin Vlastelica, Ruoxi Jia, Carole-Jean Wu, Newsha Ardalani
venue: ICLR 2026
paper: https://arxiv.org/abs/2510.01624
subtitle: "Why high SFT scores can mislead downstream RL post-training, and better proxies for RL readiness."
---
In reasoning LLM post-training, high SFT evaluation scores do not reliably predict downstream RL performance — and can even mislead, causing SFT-then-RL models to underperform RL directly on the base model. Across hundreds of models up to 12B parameters trained with SFT and GRPO on math benchmarks, we show that generalization loss on held-out reasoning examples and Pass@large-k are far stronger proxies for post-RL outcomes, improving predictive accuracy by up to 2x.
