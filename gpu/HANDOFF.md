# Notatka dla następnej sesji (człowiek albo Claude)

Stan na 2026-11-25. Pełny opis uruchamiania: `gpu/README.md`.

## Zasady od użytkownika

- **Nie pobierać na serwer żadnych zbiorów danych ani niczego innego.** Zbiory (MNIST, CIFAR itd.) już są na
  serwerze w odpowiednim katalogu: znaleźć go (albo zapytać) i ustawić `BDH_VISION_ROOT`. Teksty przerobić
  `gpu/prepare_text.py` z lokalnych kopii. Instalacja pakietów tylko po zgodzie użytkownika.
- Dużych faz nie puszczać bez zgody; najpierw `smoke` i `python3 gpu/plan.py estimate_small`.
- Przed każdym działaniem powiedzieć użytkownikowi, co się robi.
- Wyniki pushować na gałąź `bdh-gpu` repozytorium `bartSiwa/bdh_tests`.

## Co już wiadomo (CPU, `experiments/`)

- Tekst (tiny Shakespeare, ~1,6 mln parametrów, 800 kroków): BDH 1,560 nata/bajt, GPT-2 gorszy przy tej samej liczbie tokenów, ale GPT-2 trenowany tyle samo czasu co BDH prawie go dogania. BDH ok. 6× wolniejszy na krok.
- BDH bez tłumienia synaps (publiczny kod) psuje się na kontekście dłuższym niż w treningu.
- Obrazy (Fashion-MNIST, 10 epok, ~0,8 mln): BDH-Vision 90,0%, przyczynowy 90,1%, ViT 86,7%. BDH ok. 6× dłuższy trening.
- Eq. (8) z pracy vs `bdh.py`, te same hiperparametry (dobrane pod `bdh.py`), 2 ziarna: 1,672 vs 1,562. Eq. (8) traci rzadkość (x aktywne 26%→58% przez warstwy, ‖x‖ 16→56). Otwarte pytanie: czy różnica zostaje po osobnym doborze hiperparametrów i przy większej skali. To sprawdza faza `lm_hp` + `lm_main`.

## Co jest do zrobienia na GPU

Mała wersja badania na partycji `student` (2 × RTX 2080 Ti), kroki w `gpu/README.md` („Po kolei”):
smoke → text_hp → text_main → vis_hp → vis_main → vis_eqtime, wysyłane przez `gpu/slurm/submit.sh`.
Przed głównymi treningami (text_main, vis_main) zapytać użytkownika o zdanie, pokazując wynik smoke
(w tym porównanie fp16 z fp32).
Po każdej fazie: `python3 gpu/summarize.py`, commit `gpu/results/`, push na gałąź `bdh-gpu`.

## Co potem

- Dopisać wyniki do raportu z wykresami (artefakt „BDH kontra Transformery”) i do strony z wyjaśnieniem (sekcja Eq. (8)).
- Pytania, na które wyniki mają odpowiedzieć:
  1. Czy przewaga BDH na token utrzymuje się przy 12–25 mln parametrów i na większych korpusach?
  2. Czy Eq. (8) z własnymi hiperparametrami dogania `bdh.py`?
  3. Czy BDH grokuje, i szybciej czy wolniej niż Transformer? Czy rzadkość zmienia się w momencie uogólnienia?
  4. Czy przewaga BDH-Vision nad ViT zostaje na CIFAR i po dłuższym treningu oraz przy równym czasie?
