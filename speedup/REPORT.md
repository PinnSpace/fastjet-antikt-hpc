# Anti-kT raskere enn FastJet: målt resultat, runde 2

**Kort svar:** Hypotesen om 2–5× til holdt ikke på CPU. Målt gevinst over forrige runde er **1,4–1,6× for N ≤ 100, 1,0–1,4× for N = 200–1000, 1,0–1,2× for N = 2000 og 1,0× for N = 5000**. På GPU ble det 1,5–1,8× ved N = 500 og 2,5–4× ved N = 1000 (bare kjernen). Påstanden om at 700 instruksjoner per partikkel var taket, var likevel feil: tallet var for lavt målt (reelt 1009–3539), og den nye motoren bruker 484 ved N = 100.

Mot FastJet på like vilkår, 8 tråder mot 8 tråder, er motorene nå **7–9,5× raskere for N ≤ 100, 3,5–5,2× for N = 200–500 og 2,4–3,5× for større hendelser**. Alle jets har samme konstituenter som FastJets.

**Gjennom `PseudoJet` er gevinsten mindre.** Den innbyttbare pluginen gir 1,1–1,5×. `cluster_events` med `PseudoJet` inn og ut gir 2,3–5,0× på én tråd og 1,8–2,6× på 8 tråder når input flyttes inn, mindre når den kopieres. Se avsnitt 5.

## 1. Ytelse

Maskin: i3-10100F (4 kjerner/8 tråder, AVX2), GTX 960, g++ 13.3 `-O3 -march=native -DNDEBUG`. Medianer i **µs per hendelse**. Alle tall er for den eksakte modusen.

| N | R | FastJet 1 tråd | Én hendelse, 1 tråd | Batch, 1 tråd | Batch, 8 tråder | GPU, alt inkl. | CPU+GPU | FastJet 8 tråder |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 50 | 0,4 | 19,2 | 4,62 | 2,13 | 0,487 | 0,627 | 0,321 | 4,39 |
| 50 | 0,8 | 20,8 | 5,32 | 2,3 | 0,513 | 0,763 | 0,363 | 4,85 |
| 100 | 0,4 | 41,8 | 9,21 | 5,12 | 1,17 | 1,37 | 0,765 | 8,32 |
| 100 | 0,8 | 50,1 | 11,6 | 5,84 | 1,38 | 1,65 | 0,846 | 9,6 |
| 200 | 0,4 | 87 | 20,6 | 14,8 | 3,44 | 3,74 | 2,16 | 18 |
| 200 | 0,8 | 93,8 | 26,4 | 16,5 | 4,22 | 4,61 | 2,57 | 19,8 |
| 500 | 0,4 | 231 | 64,3 | 57,8 | 12,6 | 16,1 | 8,71 | 49,9 |
| 500 | 0,8 | 250 | 78,6 | 70 | 15,5 | 21,4 | 11,3 | 54,6 |
| 1000 | 0,4 | 487 | 148 | 135 | 30,3 | 39,1 | 22,4 | 107 |
| 1000 | 0,8 | 520 | 178 | 166 | 37,9 | 52,1 | 29,3 | 116 |
| 2000 | 0,4 | 1033 | 338 | 323 | 71,8 | 88 | 69,9 | 241 |
| 2000 | 0,8 | 1113 | 450 | 451 | 93,8 | 129 | 88,8 | 278 |
| 5000 | 0,4 | 2835 | 1091 | 1091 | 278 | 319 | 216 | 862 |
| 5000 | 0,8 | 3209 | 1625 | 1613 | 398 | 509 | 318 | 946 |

### Gevinst mot umodifisert FastJet

| N | R | Én hendelse, 1 tråd | Batch, 1 tråd | CPU+GPU mot 1 tråd | **8 tråder mot 8 tråder** |
|--:|--:|--:|--:|--:|--:|
| 50 | 0,4 | 4,2× | 9,0× | 60× | **9,0×** |
| 50 | 0,8 | 3,9× | 9,0× | 57× | **9,5×** |
| 100 | 0,4 | 4,5× | 8,2× | 55× | **7,1×** |
| 100 | 0,8 | 4,3× | 8,6× | 59× | **7,0×** |
| 200 | 0,4 | 4,2× | 5,9× | 40× | **5,2×** |
| 200 | 0,8 | 3,6× | 5,7× | 36× | **4,7×** |
| 500 | 0,4 | 3,6× | 4,0× | 27× | **4,0×** |
| 500 | 0,8 | 3,2× | 3,6× | 22× | **3,5×** |
| 1000 | 0,4 | 3,3× | 3,6× | 22× | **3,5×** |
| 1000 | 0,8 | 2,9× | 3,1× | 17,7× | **3,1×** |
| 2000 | 0,4 | 3,1× | 3,2× | 14,8× | **3,4×** |
| 2000 | 0,8 | 2,5× | 2,5× | 12,5× | **3,0×** |
| 5000 | 0,4 | 2,6× | 2,6× | 13,1× | **3,1×** |
| 5000 | 0,8 | 2,0× | 2,0× | 10,1× | **2,4×** |

### Gevinst mot vår forrige runde

| N | R | Én hendelse | Batch, 1 tråd | Batch, 8 tråder | GPU | CPU+GPU |
|--:|--:|--:|--:|--:|--:|--:|
| 50 | 0,4 | 1,15× | 1,61× | 1,55× | 0,99× | 1,17× |
| 50 | 0,8 | 1,06× | 1,57× | 1,58× | 0,93× | 1,15× |
| 100 | 0,4 | 1,39× | 1,45× | 1,45× | 0,96× | 1,09× |
| 100 | 0,8 | 1,16× | 1,41× | 1,43× | 1,01× | 1,22× |
| 200 | 0,4 | 1,33× | 1,26× | 1,31× | 1,11× | 1,13× |
| 200 | 0,8 | 1,08× | 1,28× | 1,22× | 1,11× | 1,12× |
| 500 | 0,4 | 1,28× | 1,40× | 1,33× | 1,83× | 1,66× |
| 500 | 0,8 | 1,08× | 1,21× | 1,11× | 1,54× | 1,42× |
| 1000 | 0,4 | 1,16× | 1,27× | 1,15× | – | – |
| 1000 | 0,8 | 1,03× | 1,11× | 1,03× | – | – |
| 2000 | 0,4 | 1,12× | 1,17× | 1,09× | – | – |
| 2000 | 0,8 | 0,96× | 0,96× | 1,01× | – | – |
| 5000 | 0,4 | 0,98× | 0,98× | 1,03× | – | – |
| 5000 | 0,8 | 0,98× | 0,99× | 1,04× | – | – |

GPU-kjernen fra forrige runde brukte ca. 160 µs ved N = 1000 (bare kjernen) og støttet ikke større hendelser.

### Slik er det målt

- **Baseline:** umodifisert FastJet 3.6.1-devel (`master`, 49b8ddb9), strategi `Best`. Klyngekoden er identisk med 3.6.0; bare kommentarer og en Windows-konfigurasjon skiller.
- **FastJet-tallene er de laveste jeg har målt** i begge rundene. I denne runden var FastJet på én tråd opptil ca. 25 % tregere, så gevinstene er ikke pyntet på.
- **Tidsgrenser:** FastJet måles uten å bygge `PseudoJet`-input, men med `ClusterSequence`-kostnaden, som motorene våre ikke har. Vår tid går fra rå (px,py,pz,E) til jets, rekombinasjoner og konstituenter. Avsnitt 5 måler like grensesnitt.
- **Batchstørrelse:** CPU 2000 hendelser for N ≤ 100, 1000 for N = 200–500, 500 for N = 1000–2000 og 250 for N = 5000. GPU og CPU+GPU 10 000 ned til 500. Alle hendelser i en måling har samme N.
- **GPU, alt inkl.** er opplasting, kjerne og nedlasting med input i låst minne. Må input kopieres dit først, koster det 2–18 % mer.
- **Støy:** skrivebordet kjørte samtidig, så regn med ±5–10 %, og mer i enkelte 8-trådsmålinger.

## 2. Svar på utfordringene

### Hvor instruksjonene går

Talt eksakt ved å kjøre den forrige enkelthendelse-motoren (v5) én instruksjon om gangen, per partikkel. Fem største grupper:

| | N = 100, R = 0,4 | N = 1000, R = 0,4 | N = 5000, R = 0,8 |
|---|--:|--:|--:|
| **Totalt** | **1009** | **1289** | **3539** |
| Første nabosøk (FP32-grenser) | 234 | 188 | 1004 |
| Nabosøk etter sammenslåing | 200 | 357 | 1890 |
| Globalt minimum | 113 | 146 | under topp 5 |
| Bygging av ruter | 98 | under topp 5 | under topp 5 |
| Løkkeadministrasjon | 80 | 103 | under topp 5 |
| y/φ for sammenslåtte jets | 71 (7 %) | 110 (8,5 %) | 122 (3,5 %) |

- **y/φ er ikke flaskehalsen.** Selv gratis y/φ ville gitt høyst 9 %. Det er likevel tatt: batch-motorene regner y/φ i FP32 med en feilgrense og går til FP64 bare når grensen kan påvirke et valg.
- **De nye motorene:** 484 instruksjoner per partikkel ved N = 100 (batch2). Batch3 ligger på ca. 960 ved N = 500, der gevinsten kommer av kortere ventetid, ikke av færre instruksjoner.

### Anti-kT-strukturen

- **Retningen på parene var alt utnyttet:** hver jet søker bare blant mykere jets, og nye jets må nesten aldri meldes til naboene (0,001 ganger per partikkel).
- **Uavhengige komponenter i ΔR < R-grafen finnes bare i små hendelser.** Største komponent, som andel av partiklene:

| N | R = 0,4 | R = 0,8 |
|--:|--:|--:|
| 100 | 21 % | 42 % |
| 200 | 19 % | 82 % |
| 500 | 52 % | 100 % |
| 1000 | 99 % | 100 % |
| 5000 | 100 % | 100 % |

  Grafen henger altså sammen nettopp der oppdeling skulle ha hjulpet.
- **Isolerte harde frø** (ingen hardere jet innen 2R) dekker 26–34 % av partiklene for N ≥ 500. Selv om de var gratis, ville taket vært ca. 1,4×, før kostnaden ved å finne dem.
- **Lokale minima** kan ikke sertifiseres uten forbehold: en sammenslått jet flytter seg og kan nå inn i naboområdet. Overlappende strimler som retter opp dette, må regne 2–3 ganger så mye ved R = 0,4. Begge deler er forkastet ut fra beregninger, ikke bygget og målt.

### Fra 1 til 8 tråder

- **0,63 µs ved N = 50 var GPU-kjernen**, ikke CPU-batchen. CPU-batchen var 3,4 µs på én tråd og 0,75 µs på 8.
- **4 tråder skalerte nesten perfekt** (3,9×). De siste 4 er hyperthreads som deler regneenheter med de første, og ga bare ca. 1,2×. Det var ikke tap i NUMA (én sokkel), trådoppvåkning eller malloc.
- **For store hendelser var delt L3 (6 MB) grensen.** Åtte samtidige hendelser per tråd ved N = 1000 trengte ca. 10 MB til sammen og var tregere på 8 tråder enn på 4. Arbeidssettet er gjort mindre, og på mange tråder tas de største hendelsene én om gangen.

### GPU for N ≥ 500

Den nye kjernen (`fastakt_gpu_tiles.cu`) lar 16 eller 32 GPU-tråder dele én hendelse og deler flaten i ruter. Ved N = 1000 gikk den fra 160 til ca. 40 µs. **GTX 960 slår likevel ikke 8 CPU-tråder for N ≥ 500 alene**; CPU-en er 1,15–1,4× raskere. Sammen gir de 1,0–1,45× over bare CPU.

## 3. Korrekthet

Mot umodifisert FastJet:

| | Batch2 | Batch3 | Batch3, én og én | GPU |
|---|--:|--:|--:|--:|
| Tilfeller / hendelser per tilfelle | 19 / 400 | 19 / 400 | 19 / 400 | 24 / inntil 96 |
| Samme jet-antall og konstituenter | 100 % | 100 % | 100 % | 100 % |
| Største firervektorfeil | **0 (bit-identisk)** | **0** | **0** | **0** |
| Hendelser med ulik rekkefølge i historikken | 2 | 2 | 2 | 0 |

- **Kanttilfeller:** N = 0–8, null pt, φ rundt 0 og ±π, kollineære splittinger, ultramyke partikler, tett kjerne, |y| opp til 12, varierende R. Null og én partikkel og null pt er testet gjennom `cluster_events`.
- **De 2 avvikene** er samme hendelse ved to R-verdier. To uavhengige rekombinasjoner har d_ij som er like innenfor FP64-avrunding. Jetene er like.
- **Stresstest:** 974 000 tilfeldige hendelser i seks former gjennom batch-motorene, sammenlignet med v5 (som er verifisert mot FastJet): **0 avvik**. Testen kom til fordi de vanlige testene slapp gjennom en feil under utviklingen, som rammet ca. én av 46 000 vanlige hendelser og oftere tette kjerner. Den er rettet.
- **FP32-marginene er målt** på 40 millioner jets: største feil er 0,79 (batch2) og 0,89 (batch3) av det motorene tar høyde for. Det er en målt margin, ikke et formelt bevis.
- **Unntak fra bit-identisk:** når partikler ligger ned mot 10⁻¹³ fra hverandre, er avstander like innenfor avrunding, og summene kan tas i en annen rekkefølge. I 3600 slike hendelser var konstituentene alltid like, og 43 hendelser avvek i siste siffer (høyst 2,2·10⁻¹⁶). Dette gjelder `cluster_events` og motorene, ikke pluginen.

## 4. Hva som virket, og hva som ble forkastet

**Virket:**

1. **Batch2** (N ≤ 300): åtte hendelser i takt med sertifisert FP32. 1,3–1,6×.
2. **Batch3** (N opp til 2000): hendelsene flettes, og hver har egne rader sortert i sektorer. Å dele oppdateringen i korte faser på tvers av hendelsene fjernet ventetid og ga 17–20 % alene.
3. **Batch3 med én hendelse** slår v5 med 1,03–1,4× for N ≤ 1000, og for N = 2000 ved R = 0,4.
4. **GPU-kjerne med ruter:** 1,5–1,8× (N = 500) og 2,5–4× (N = 1000).

**Forkastet:**

| Forsøk | Resultat |
|---|---|
| Batch3 med ruter i stedet for sektorer | Riktig, men tregere (171–189 ns per partikkel mot 137–165) |
| Oppdeling i komponenter, frø eller strimler | Se avsnitt 2; for liten mulig gevinst |
| 16-bits heltall, 16 om gangen | Beregnet til bare ca. 20 % færre operasjoner; ikke bygget |
| Utrulling og løsere divisjon på GPU | Ingen gevinst |
| Tråder inne i én hendelse (forrige runde) | Synkronisering koster mer enn arbeidet |

**Et hull som ble tettet:** ekstremt kollineære hendelser tvang de nye motorene over i FP64 nesten hele tiden, og de ble opptil 20× tregere enn FastJet. Nå har hver hendelse et arbeidsbudsjett; er det brukt opp, tar v5 over. Verste målte tilfelle innenfor bruksområdet er da omtrent som FastJet. GPU-kjernen er ikke målt på slike hendelser.

**Gjenværende tak:** Jeg vet ikke om dette er det endelige taket. Ved N = 5000 og R = 0,8 går ca. 80 % av instruksjonene til nabosøk, og jeg fant ingen eksakt måte å kutte det på. For små hendelser på 8 tråder er det de fire kjernenes regneenheter som begrenser.

## 5. FastJet-grensesnitt

`speedup/plugin` kobler CPU-motorene til FastJet uten å endre FastJets egne filer. GPU-motoren er ikke med.

```cpp
#include "fastakt/AntiKtPlugin.hh"

// 1. Som en vanlig FastJet-plugin
fastakt::AntiKtPlugin plugin(0.4);
fastjet::ClusterSequence cs(particles, fastjet::JetDefinition(&plugin));
std::vector<fastjet::PseudoJet> jets = sorted_by_pt(cs.inclusive_jets(5.0));

// 2. Mange uavhengige hendelser: R = 0.4, ptmin = 5, 8 tråder
std::vector<fastakt::EventJets> result = fastakt::cluster_events(std::move(events), 0.4, 5.0, 8);
for (const fastjet::PseudoJet & c : result[0].jets[0].constituents()) c.user_index();
```

- **Pluginen** gir en fullverdig `ClusterSequence` og bruker v5 med FastJets egne tall for rapiditet, asimut og pt². Avstandene i historikken er like bit for bit.
- **`cluster_events`** bruker de nye motorene. `jet.constituents()` gir partiklene tilbake med `user_index` og `user_info`, også etter at resten av resultatet er borte. Det finnes ingen `ClusterSequence` bak, så arealer og substruktur krever pluginen.
- **`std::move(events)`** flytter partiklene inn i resultatet i stedet for å kopiere dem, og er klart raskere.
- **Andre rekombinasjonsskjemaer** og momenta over 10¹⁴⁰ går til FastJets egen klynging.

### Verifisert mot testsuiten

| Test | Resultat | Klynginger gjennom pluginen |
|---|---|--:|
| FastJets ctest (5 programmer) | 5/5 | 2337 |
| md5-regresjoner, alle strategier | alle tilgjengelige OK | 800 |
| md5-regresjoner, arealer | alle tilgjengelige OK | 500 |
| md5-regresjoner, bakgrunn | alle tilgjengelige OK | 100 |
| Historikk mot FastJet, N = 50–5000, R = 0,2–1,2 | 7756 av 7760 bit-identiske | 7760 |
| `cluster_events`, 1543 hendelser med blandet N, R = 0,4, 0,8 og 2 | alle jets like | – |
| Konstituenter, `user_index` og `user_info` | bevart | – |

De 4 øvrige historikkene har eksakt like avstander i en annen innbyrdes rekkefølge. FastJets testsuite går gjennom pluginen, altså v5. De nye batch-motorene er verifisert med sammenligningene over, ikke av testsuiten. CGAL, PxCone og Python var ikke med i bygget.

### Hastighet med `PseudoJet` inn og ut

µs per hendelse. Gevinsten er mot FastJet med like mange tråder.

| N | R | FastJet, 1 tråd | Plugin | `cluster_events`, kopi | `cluster_events`, flytting | FastJet, 8 tråder | Plugin | `cluster_events`, kopi | `cluster_events`, flytting |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 50 | 0,4 | 21,1 | 16,2 (1,3×) | 6,8 (3,1×) | 5,33 (4,0×) | 4,7 | 3,65 (1,3×) | 3,05 (1,5×) | 2,26 (2,1×) |
| 50 | 0,8 | 23 | 16,9 (1,4×) | 6,04 (3,8×) | 4,74 (4,8×) | 4,9 | 3,81 (1,3×) | 2,82 (1,7×) | 1,95 (2,5×) |
| 100 | 0,4 | 44,9 | 34,9 (1,3×) | 13,7 (3,3×) | 11,2 (4,0×) | 8,56 | 7,42 (1,2×) | 6,36 (1,3×) | 4,42 (1,9×) |
| 100 | 0,8 | 52,4 | 35,9 (1,5×) | 12,6 (4,1×) | 10,4 (5,0×) | 9,82 | 7,63 (1,3×) | 5,56 (1,8×) | 3,83 (2,6×) |
| 200 | 0,4 | 93,7 | 72,4 (1,3×) | 33,5 (2,8×) | 28,7 (3,3×) | 17,4 | 14,7 (1,2×) | 14,3 (1,2×) | 9,71 (1,8×) |
| 200 | 0,8 | 100 | 74,8 (1,3×) | 30 (3,3×) | 25,9 (3,9×) | 20,1 | 15 (1,3×) | 12,8 (1,6×) | 8,53 (2,4×) |
| 500 | 0,4 | 241 | 205 (1,2×) | 95,9 (2,5×) | 85 (2,8×) | 49,6 | 41,5 (1,2×) | 40,7 (1,2×) | 27,4 (1,8×) |
| 500 | 0,8 | 261 | 206 (1,3×) | 102 (2,6×) | 87,2 (3,0×) | 54,5 | 42 (1,3×) | 39,1 (1,4×) | 27,6 (2,0×) |
| 1000 | 0,4 | 516 | 413 (1,2×) | 222 (2,3×) | 182 (2,8×) | 107 | 90,5 (1,2×) | 65,4 (1,6×) | 55,8 (1,9×) |
| 1000 | 0,8 | 553 | 429 (1,3×) | 238 (2,3×) | 201 (2,8×) | 118 | 94,9 (1,2×) | 68,1 (1,7×) | 57,9 (2,0×) |
| 2000 | 0,4 | 1060 | 858 (1,2×) | 473 (2,2×) | 396 (2,7×) | 274 | 251 (1,1×) | 144 (1,9×) | 114 (2,4×) |
| 2000 | 0,8 | 1169 | 957 (1,2×) | 573 (2,0×) | 503 (2,3×) | 286 | 257 (1,1×) | 183 (1,6×) | 144 (2,0×) |

**Hvorfor 8 tråder gir mindre her:** resultatet frigjøres på én tråd, og det er med i tiden. Ved N = 50 tar selve kallet ca. 1,4 µs og frigjøringen ca. 1,0 µs (`results/plugin_split.txt`). I tillegg kommer lesing av `PseudoJet`-objektene, som er langt større enn fire tall.

## Bruk

```bash
bash speedup/build.sh
```

```bash
bash speedup/plugin/run_tests.sh
```

FastJet må være bygget først; kommandoen står øverst i `build.sh`. Målingene trenger hendelsesfiler i `build/speedup/ev`, laget med `make_events`.

| Fil i `src/` | Innhold |
|---|---|
| `fastakt.hh` | velger motor ut fra N, R og antall tråder |
| `fastakt_batch2.hh`, `fastakt_batch3.hh` | de nye batch-motorene |
| `fastakt5.hh` | v5: store hendelser, pluginen og reserve |
| `fastakt_gpu.hh`, `fastakt_gpu_kernel.cu`, `fastakt_gpu_tiles.cu` | GPU, opp til 6000 partikler |
| `verify_*.cc`, `batch_error.cc` | verifikasjon |
| `fastakt_batch.hh` | forrige batch-motor, beholdt for den ikke-eksakte FP32-modusen |

Motorene dekker bare anti-kT med E-skjema. Batch-motorene brukes opp til R = 1,3; over det tar v5 over. Rådata ligger i `results/`.
