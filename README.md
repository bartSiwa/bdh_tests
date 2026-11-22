# bdh_tests

Eksperymenty porównujące **BDH (Baby Dragon Hatchling)** z Transformerami w małej skali, na CPU.

- `bdh.py`, `train.py`: oryginalna implementacja BDH z [pathwaycom/bdh](https://github.com/pathwaycom/bdh), bez zmian (licencja MIT, `LICENSE-bdh.md`).
- Praca: Kosowski i in., *The Dragon Hatchling*, arXiv:2509.26507.

## Eksperymenty

### 1. Tekst: BDH, GPT-2 i LSTM (Tiny Shakespeare, model bajtowy)

Modele mają po ok. 1,65 mln parametrów. Batch 16 × 256 bajtów, AdamW lr 1e-3, bf16, CPU.

| Model | Kroki | Trening | Strata walidacyjna | Bity na bajt |
|---|---|---|---|---|
| LSTM | 800 | 2 min | 1,985 | 2,86 |
| GPT-2 (nanoGPT) | 800 | 9 min | 2,175 | 3,14 |
| **BDH** | 800 | 43 min | **1,560** | **2,25** |
| GPT-2 (ten sam czas co BDH) | 3605 | 40 min | 1,610 | 2,32 |

Wnioski:
- Przy tej samej liczbie tokenów BDH jest wyraźnie lepszy. Przy tym samym czasie obliczeń wychodzi praktycznie remis.
- Wersja rekurencyjna BDH (stały stan synaps ρ, token po tokenie) daje te same logity co wersja równoległa (różnica ok. 5·10⁻⁶).
- Stan BDH ma stały rozmiar 3,1 mln liczb, a KV cache GPT-2 rośnie o 2048 liczb na token. Punkt równowagi to ok. 1500 tokenów.
- Publiczny kod BDH nie tłumi starych synaps. Po przekroczeniu długości z treningu (256) strata rośnie z 1,4 do 3,1.

### 2. Obrazy: BDH-Vision i ViT (Fashion-MNIST)

`experiments/vision/bdh_vision.py` przerabia BDH na obrazy:
- łatki 4×4 przez projekcję liniową,
- RoPE 2D w przestrzeni neuronów,
- dwukierunkowy stan synaps ρ = Σ k·vᵀ zbierany z całego obrazu.

Rdzeń modelu jest bez zmian. Porównanie z ViT o tej samej liczbie parametrów (ok. 0,8 mln), 10 epok.

## Uruchomienie

```bash
pip install torch numpy requests torchvision
curl -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
experiments/run_all.sh                 # tekst
python3 experiments/analyze.py         # analiza
experiments/vision/run_vision.sh       # obrazy
python3 experiments/export_csv.py      # CSV do raportu
```

Wyniki trafiają do `experiments/results/`.

Ograniczenia: jedno ziarno losowe, brak strojenia hiperparametrów, mała skala i tylko CPU.
