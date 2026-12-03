# BDH na GPU (GMUM, partycja `student`)

Kontynuacja eksperymentów z `experiments/` (CPU). Obecny plan to **mała wersja badania** na 2 kartach
RTX 2080 Ti (11 GB): najpierw tekst i wizja, małe modele (0,8–1,6 mln parametrów), żeby szybko mieć wyniki.
Większe rozmiary, inne korpusy i grokking są w kodzie, ale odłożone na później.

## Zasady

- **Niczego nie pobieramy na serwer.** Obrazy z `/shared/sets/datasets` (układ torchvision), tekst to
  TinyStories z `/shared/sets/datasets/tinystories` czytany prosto z pliku `.txt`. Hugging Face w trybie offline.
- **Nic nie instalujemy.** Zadania działają w gotowym obrazie `/shared/sets/singularity/pytorch_24.12-py3.sif`
  (PyTorch 2.6, torchvision 0.20).
- **Na `gw.gmum` tylko lekkie rzeczy:** `git`, `python3 gpu/plan.py`, `bash gpu/slurm/submit.sh`, `squeue`, logi.
  Trening idzie wyłącznie przez SLURM.
- Każde zadanie: 1 GPU, 4 CPU, 16 GB RAM; najwyżej 2 naraz (limit partycji `student`).

## Precyzja

RTX 2080 Ti nie ma bf16, więc trening idzie w fp16 ze skalowaniem straty (GradScaler), dokładnie jak w
oryginalnym `train.py` BDH. Jedna różnica: **uwaga BDH liczona jest w fp32**, bo nie ma softmaxu i jej sumy
rosną z długością tekstu (w Eq. (8) zmierzyliśmy do ~34 000 przy długości 256, a limit fp16 to 65 504).
Przebieg próbny porównuje fp16 z czystym fp32 (`--precision fp32`). Wynik na RTX 2080 Ti: te same straty,
ale przy tekście fp32 było ok. 1,7× szybsze (fp16 wymaga konwersji wokół uwagi liczonej w fp32), więc
**fazy tekstowe idą w fp32**, a wizja w fp16 ze skalowaniem (tam fp16 jest szybsze). Wyniki zapisują liczbę pominiętych kroków
(`skipped_steps`) i strat innych niż liczba (`nonfinite_losses`).

## Punkty kontrolne

Co 10 minut treningu (`--ckpt_every_min`) i 3 minuty przed limitem czasu SLURM zapisywany jest stan treningu
(wagi, optymalizator, skaler, numer kroku, stan losowania) do `$BDH_CKPT/resume/<tag>.pt` (domyślnie
`~/bdh_ckpt`), nadpisywany za każdym razem. Przerwane zadanie wraca do kolejki i kontynuuje od punktu kontrolnego
dokładnie tak, jakby przerwy nie było (sprawdzone: ten sam wynik co do ostatniej cyfry). Po zakończeniu punkt
kontrolny jest usuwany; końcowe wagi (`--save`, tylko główne treningi) trafiają do `$BDH_CKPT/lm/` i `vision/`.
Rozmiar: ok. 20 MB punktu kontrolnego i 6 MB wag na model.

## Po kolei

Na `gw.gmum`:

```bash
git clone -b bdh-gpu https://github.com/bartSiwa/bdh_tests && cd bdh_tests
```

1. **Przebieg próbny** (ok. 10 krótkich zadań; QoS `quick`, bo `test` pozwala mieć tylko 2 wysłane zadania):
   ```bash
   python3 gpu/plan.py smoke && bash gpu/slurm/submit.sh gpu/queues/smoke.txt quick 01:00:00
   ```
   Po zakończeniu (`squeue -u $USER` jest puste):
   ```bash
   python3 gpu/plan.py estimate_small
   ```
   pokazuje szybkość, pamięć, porównanie fp16/fp32 i szacowany czas reszty.
2. **Tekst, dobór hiperparametrów:**
   ```bash
   python3 gpu/plan.py text_hp && bash gpu/slurm/submit.sh gpu/queues/text_hp.txt
   python3 gpu/sweep.py pick lm --size xs --data tinystories
   ```
3. **Tekst, główne treningi:** `python3 gpu/plan.py text_main && bash gpu/slurm/submit.sh gpu/queues/text_main.txt`
4. **Wizja, dobór hiperparametrów:** `python3 gpu/plan.py vis_hp && bash gpu/slurm/submit.sh gpu/queues/vis_hp.txt`,
   potem `python3 gpu/sweep.py pick vision --vsize xs --data cifar10`
5. **Wizja, główne treningi:** `python3 gpu/plan.py vis_main && bash gpu/slurm/submit.sh gpu/queues/vis_main.txt`
6. **ViT przy równym czasie:** `python3 gpu/plan.py vis_eqtime && bash gpu/slurm/submit.sh gpu/queues/vis_eqtime.txt`

Kroki 2 i 4 mogą iść równolegle (każdy zajmie najwyżej 2 karty, więc razem i tak po 2 naraz w kolejce).
Ponowne `submit.sh` dla tej samej kolejki wysyła tylko to, co nie ma jeszcze wyniku.

Wyniki: `gpu/results/` (JSON) i `python3 gpu/summarize.py` → `gpu/results/summary/*.csv`. Żeby je przenieść:
`git add gpu/results && git commit -m "wyniki" && git push`. Logi zadań: `gpu/logs/`.

## Pliki

| Plik | Do czego |
|---|---|
| `lm_models.py` | BDH z repo (`bdh.py`, te same obliczenia), BDH według Eq. (8), GPT-2 |
| `vision_models.py` | BDH-Vision i ViT |
| `tests/test_models.py` | nowe implementacje dają te same logity co oryginały |
| `train_lm.py`, `train_vision.py`, `grokking.py` | treningi (fp16 + skalowanie, punkty kontrolne) |
| `sweep.py` | siatka hiperparametrów, osobno dla każdego modelu; `pick` wybiera najlepsze na zbiorze walidacyjnym |
| `plan.py` | tworzy kolejki zadań dla faz; `estimate_small` szacuje czas z przebiegu próbnego |
| `slurm/submit.sh`, `slurm/array_job.sh` | wysyłają kolejkę jako tablicę zadań SLURM, uruchamiają w obrazie Singularity |
| `resume.py` | punkty kontrolne |
| `summarize.py` | tabele CSV z wynikami |
| `run_queue.sh`, `run_all.sh`, `slurm/job.sbatch` | stary sposób (jedno zadanie z kilkoma GPU); na GMUM nie używać |

Dobór hiperparametrów używa zbioru walidacyjnego: dla TinyStories pierwsza połowa oficjalnego pliku
`valid`, dla CIFAR-10 5000 obrazów wydzielonych z treningu. Druga połowa `valid` i zbiór testowy CIFAR-10 służą
tylko do raportowania wyników.
