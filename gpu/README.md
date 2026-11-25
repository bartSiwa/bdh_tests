# BDH na GPU: większa skala, grokking, więcej zbiorów, Eq. (8) z doborem hiperparametrów

Ten katalog to kontynuacja eksperymentów z `experiments/` (CPU, modele 0,8–1,6 mln parametrów, krótkie treningi).
Wszystko tutaj działa na CUDA (bf16), a w razie braku GPU również na CPU, ale tylko do testów.

## Co jest w środku

| Plik | Do czego |
|---|---|
| `lm_models.py` | BDH z repo (`bdh.py`, te same wagi i obliczenia), BDH według Eq. (8) z pracy, GPT-2. Rozmiary `xs`/`s`/`m`/`l` (1,6 / 12,7 / 25 / 57 mln parametrów, BDH i GPT-2 wyrównane) |
| `vision_models.py` | BDH-Vision i ViT, rozmiary `xs`/`s`/`m` (0,8 / 2,7 / 21 mln, `m` = szerokość ViT-S) |
| `tests/test_models.py` | sprawdza, że nowe implementacje dają **te same logity** co oryginały i że checkpointing nie zmienia gradientów |
| `prepare_text.py` | przerabia **lokalne** kopie enwik8, text8, WikiText-103 i Shakespeare'a na pliki bajtowe; niczego nie pobiera |
| `check_data.py` | sprawdza, czy wszystkie zbiory są na miejscu (bez pobierania) |
| `train_lm.py` | trening modelu językowego na bajtach: krzywe, strata val/test w bitach na bajt, szybkość, pamięć, rzadkość, długi kontekst |
| `train_vision.py` | MNIST, Fashion-MNIST, SVHN, CIFAR-10, CIFAR-100; augmentacja na GPU, label smoothing, opcjonalny mixup |
| `grokking.py` | arytmetyka modularna (a+b, a/b, a²+ab+b² mod 97), kiedy model zapamiętuje, a kiedy uogólnia |
| `sweep.py` | siatka lr × weight decay × dropout; ten sam protokół dla każdego modelu; `pick` wybiera najlepsze na zbiorze walidacyjnym |
| `plan.py` | tworzy kolejki zadań dla faz; `estimate` liczy godziny GPU z przebiegów próbnych |
| `run_queue.sh` | uruchamia kolejkę na wszystkich widocznych GPU; gotowe zadania pomija, więc można wznawiać |
| `run_all.sh` | wszystkie fazy po kolei |
| `summarize.py` | zbiera wyniki do CSV w `results/summary/` (średnia i odchylenie po ziarnach) |
| `slurm/job.sbatch` | szablon zadania SLURM (do uzupełnienia: partycja, liczba GPU) |

## Jak uruchomić na serwerze GMUM

**Na serwerze niczego nie pobieramy.** Zbiory danych już tam są; skrypty tylko je czytają
(`download=False`, Hugging Face w trybie offline). Środowisko Pythona: użyć istniejącego (moduły / conda na
serwerze); doinstalowanie czegokolwiek tylko po uzgodnieniu.

```bash
git clone -b bdh-gpu https://github.com/bartSiwa/bdh_tests && cd bdh_tests
export BDH_VISION_ROOT=/ścieżka/do/zbiorów/obrazów   # układ torchvision: MNIST/, FashionMNIST/, cifar-10-batches-py/, ...
export BDH_TEXT_ROOT=$PWD/data/text                  # tu trafią pliki bajtowe (tylko nasze, poza katalogiem ze zbiorami)
python gpu/prepare_text.py --enwik8 ŚCIEŻKA --text8 ŚCIEŻKA --wikitext103 ŚCIEŻKA --shakespeare ŚCIEŻKA
python gpu/tests/test_models.py                      # równoważność z oryginałami
bash gpu/run_all.sh check smoke                      # czy wszystkie zbiory są; krótkie przebiegi próbne
python gpu/plan.py estimate                          # ile godzin GPU zajmą kolejne fazy
```

Jeśli zbiory obrazów są w innym układzie niż torchvision (np. ImageFolder, .npz), trzeba dopisać ich wczytywanie
w `train_vision.py` (funkcja `load`), a nie pobierać kopii.

Potem fazy po kolei (bezpośrednio albo przez `sbatch gpu/slurm/job.sbatch FAZA ...`):

1. `lm_hp`: siatka hiperparametrów dla BDH, BDH Eq. (8) i GPT-2 (rozmiar `s`, enwik8, 3000 kroków, 30 ustawień na model). Na koniec `sweep.py pick` zapisuje `results/hp_best/*.json`.
2. `lm_main`: długie treningi z najlepszymi ustawieniami: `s` (20 tys. kroków, 3 ziarna) i `m` (30 tys., 2 ziarna) na enwik8, text8 i WikiText-103, plus Shakespeare w rozmiarze `xs`.
3. `lm_eqtime`: GPT-2 trenowany tyle samo czasu co BDH; liczbę kroków wylicza się z zmierzonej szybkości.
4. `grok`: 63 krótkie zadania, kilka na jednym GPU.
5. `vis_hp`: siatka dla BDH-Vision i ViT na CIFAR-10, ze zbiorem walidacyjnym wydzielonym z treningu (test nietknięty).
6. `vis_main`: 5 zbiorów × 3 ziarna w rozmiarze `s`, rozmiar `m` na CIFAR-10/100, BDH przyczynowy.
7. `vis_eqtime`: ViT trenowany tyle samo czasu co BDH-Vision.

Wyniki trafiają do `gpu/results/` jako JSON i do `gpu/results/summary/*.csv`. Żeby je przenieść z powrotem:
`git add gpu/results && git commit -m "wyniki GPU" && git push`. Wagi modeli (`--save`) idą do `ckpt/`, który nie jest w gicie.

## Decyzje i zastrzeżenia

- **Eq. (8) z własnymi hiperparametrami.** Każdy model ma własną siatkę i własne najlepsze ustawienie, wybrane na zbiorze walidacyjnym. Wybór jest robiony na rozmiarze `s`, a potem przenoszony na `m`. To przybliżenie: optymalny lr zwykle maleje z rozmiarem. Jeśli najlepszy lr wypada na brzegu siatki, `pick` to zgłasza.
- **Krótki budżet w przeszukiwaniu** (15% długiego treningu) faworyzuje ustawienia, które szybko startują. Ten sam protokół dla wszystkich modeli.
- **Pamięć BDH.** BDH trzyma aktywacje o rozmiarze batch × bloki × liczba neuronów (16–50 tys.) w każdej warstwie. Dlatego `s` i `m` używają checkpointingu warstw i mikro-batchy. Przebieg `smoke` pokaże szczytową pamięć; jeśli brakuje, zmniejsz `--micro_batch` w `plan.py` (`LM_MEM`).
- **Koszt obliczeń.** BDH przy tej samej liczbie parametrów wykonuje kilka-kilkanaście razy więcej operacji na token niż GPT-2 (każda warstwa liczy macierze d × n z n ≫ d). Na GPU rzadkie aktywacje tego nie zmniejszają. Stąd fazy z równym czasem.
- **Grokking.** Ustawienia jak w literaturze (AdamW, wd 1,0, batch 512, 50 tys. kroków). Kontrola bez weight decay pokazuje, czy uogólnienie zależy od regularyzacji, jak u Transformerów.
- **Długi kontekst** mierzony tylko dla BDH (GPT-2 ma wyuczone pozycje do długości bloku). Publiczny kod BDH nie ma tłumienia starych synaps, więc spodziewana jest degradacja jak na CPU.
- Ustawienia treningu różnią się od tych z CPU (weight decay tylko na macierzach, betas 0,9/0,95, label smoothing w wizji), więc liczb nie należy porównywać jeden do jednego z `experiments/`.
