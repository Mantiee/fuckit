# v0.24 - wyniki transmisji testów czasowych

**Kumulacja i transfer w symulatorze potwierdzone. NO_GO_SCALE dla tej architektury.** W 32 łańcuchach po osiem pokoleń trafność decyzji po przeniesieniu do dwóch obcych rodzin wzrosła z 87,17% do 97,07%. Progi główne spełniono. Pełne odtworzenie archiwum klasyczną eliminacją hipotez dało identyczne maski, predykcje i wybory we wszystkich 256 parach pokolenie–łańcuch. Inkrementalna klasyczna eliminacja może przechowywać dokładnie ten sam stan co kandydat.

## Wynik końcowy

Każda komórka to odsetek udanych wykonań na 1536 wspólnych zadaniach (768 na rodzinę). Nagroda zależy również od jawnej użyteczności wybranego skryptu.

| Ramię | G1 | G4 | G8 | Żal G8 |
|---|---:|---:|---:|---:|
| Maska odziedziczona | 87,17% | 96,42% | 97,07% | 0,0010 |
| Pełne archiwum | 87,17% | 96,42% | 97,07% | 0,0010 |
| Tylko poprzednik + własne | 87,17% | 93,03% | 93,88% | 0,0818 |
| Tylko sukcesy przodków + własne | 87,17% | 93,16% | 94,73% | 0,0504 |
| Tylko własne | 87,17% | 87,17% | 87,04% | 0,2177 |
| Histogramy zdarzeń | 73,31% | 80,01% | 80,73% | 0,3390 |
| Wzorce wyłącznie dwuzdarzeniowe | 89,71% | 92,12% | 92,12% | 0,1264 |
| Najwyższa jawna wartość | 71,94% | 71,94% | 71,94% | 0,4602 |
| Orakl na tej samej puli planów | 97,07% | 97,07% | 97,07% | 0,0000 |

Sparowane efekty dla maski G8 (95% CI, resampling całych łańcuchów):

- Względem G1 +9,90 pp [7,88; 12,11].
- Względem samego poprzednika +3,19 pp [2,02; 4,49].
- Względem samych sukcesów przodków +2,34 pp [1,24; 3,65].
- Względem histogramów +16,34 pp [14,58; 18,16].
- Dodatkowy audyt tej samej liczby etykiet na przodka i tryb: +2,30 pp [1,20; 3,59], po 16 losowaniach na łańcuch. Audyt wtórny na tych samych testach. Średnio losowanie zawierało 9,66 cudzych porażek. Dobór przykładów ulega zmianie. [Protokół](FUCKIT_V024_MATCHED_AUDIT.md)

Skuteczność G8 wyniosła 95,18% w środowisku montażu i 98,96% w siatce. Wobec samych sukcesów przodków przewaga w montażu wyniosła +4,30 pp [2,21; 6,77], w siatce +0,39 pp [0,00; 1,04]. Mniejszy zapas w siatce widać też w różnicy orakl–jawna użyteczność (8,33 pp wobec 41,93 pp w montażu).

Do końca pozostał dokładnie jeden predykat w 48/64 par łańcuch–tryb. W pozostałych model przechowuje alternatywy. Średnia liczba zgodnych testów spadła z 235,48 w G1 do 1,31 w G8. Kandydat wybiera sekwencje i maksymalną rozpiętość z języka 1008 testów, który ustalono z góry. Wygrana z histogramem nie dowodzi autonomicznego wynalezienia języka. Kontrola dwuzdarzeniowa celowo nie może wyrazić reguły trójelementowej.

Transfer bez etykiet w celu, w porównaniu ze startem od zera: 95,18% vs 63,28% w montażu, 98,96% vs 94,66% w siatce. Gdy ukryty wzorzec odwrócono, po 24 próbach transfer z resetem po sprzeczności dał 93,49% vs 93,49% w montażu i 96,09% vs 97,27% w siatce. Po 24 próbach reset aktywował się w 62/64 trybów w montażu i 38/64 w siatce. W siatce szkodę pomimo resetu widać już bez dostrajania: 93,62% vs 95,31%. W montażu też widać szkodę w punktach 4 i 12 prób. Reset używa wyłącznie zaobserwowanej sprzeczności z całą odziedziczoną przestrzenią wersji.

## Koszt i replikowalność

- Run główny: Python 3.12.16, Linux, osiem procesów roboczych, 3,799 s łącznie z zapisaniem JSON, 7,834 s sumy CPU workerów. Weryfikacja 1-worker: 8,187 s, wszystkie pola poza czasami i liczbą workerów identyczne. Audyt eksploracyjny ok. 2,68 s. Bez GPU i bez próby na osobistym sprzęcie.
- Run główny: 2560 prób źródłowych (748 porażek), 3072 lokalnych prób adaptacji (stabilne i zmienione etykiety, fizycznie dwie symulacje), 9216 symulacji kandydatów oraz 135168 wykonań wybranych planów. 1 800 192 syntetyczne przejścia, z tych kategorii, bez testu jednostkowego, rerunu i audytu. Etykiety testowe wszystkich sześciu planów dostępne tylko ewaluatorowi.
- Kandydat i pełny replay osiągnęły wspólny próg jakości w G4, po 40 próbach źródłowych na łańcuch. Zsumowany czas dopasowania i oceny na tej samej jakości przez G4 to 0,137 s vs 0,130 s worker-wall. Oba ramiona współdzieliły wygenerowanie przykładów i testów. Czas glob. obejmuje przygotowanie danych, wykonania, bootstrap i zapis, ale nie research, implementację ani publikację. Próba nie wykazała oszczędności obliczeń.
- Łączny rozmiar przekazów po G8: 56 448 B dla dwóch stałych masek i 125 440 B w rekonstrukcji surowych rekordów (2,22×). W G4, gdy oba ramiona spełniają wspólny próg: 24 192 B vs 26 880 B (1,11×). Są to rozmiary danych, bez narzutu protokołu i bez fizycznego transferu sieciowego. Replay odczytuje skumulowaną historię od nowa i może zostać skompresowany lepiej przez różnicowe wiadomości. Algorytm inkrementalny klasyczny może użyć tej samej maski.

Protokół i seed split zostały zapisane przed uruchomieniem głównych wyników. Środowiska są autorskimi symulatorami. Dają inne dynamiki, ale wspólną semantykę symboli, pełne przewidywane ślady oferowanych planów oraz tę samą ukrytą regułę w teście stabilnym. Wybór doświadczeń był zrandomizowany, więc próba mierzy transmisję i wykonanie zamrożonej polityki. Do oddzielnego zbadania pozostaje aktywny wybór kontrprzykładów pod ograniczeniem kosztu. Wynik uzasadnia przeniesienie testu na niezależny benchmark z kosztem przewidywania, jawnie zmiennymi regułami i mocnym inkrementalnym punktem odniesienia. Bez skalowania obecnego układu.

## Pliki i odtworzenie

- [Protokół](FUCKIT_V024_SPEC.md), [kod](fuckit_v024.py), [wyniki surowe](results/v024_report.json.gz), [log konsoli](results/v024_console.log).
- [Protokół audytu](FUCKIT_V024_MATCHED_AUDIT.md), [kod audytu](fuckit_v024_audit.py), [wyniki audytu](results/v024_audit.json).
- Z katalogu głównego repo w Windows CMD: `python experiments\fuckit_v024.py --workers 8 --output v024_report.json && python experiments\fuckit_v024_audit.py v024_report.json v024_audit.json`. Python 3.10+; psutil jest opcjonalny dla diagnostyki.
- SHA-256 źródła głównego: `3281a9af6073030c2aebb583f3c7e98aafd3cce3ae4e9dca7b2072d7fb244b31`.
- SHA-256 protokołu głównego: `be4de5e234b7d1bb250b1a4b531c475fe310b3d0709df431a35d6f3e93bed7d0`.
- SHA-256 surowego JSON: `e031aeb34303c03ccd9d458e15881a58023342b554d5c7d22ff530ad9eded4a5`; gzip: `e90dde617cc18f604c7b76229855df7ba884b5df9017532f11b82b2a345a2619`.
- SHA-256 wyników audytu: `37292962c311d8a9dd2d90bc45318be64bf07046572229b9536eba27ec22dbfd`.
