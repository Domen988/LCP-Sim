**Zadeva:** Razmik med LCP-ji, rezultati simulacije

Živjo,

lanski simulator sem pognal na vprašanje razmika. Geometrija je ista kot lani: panel 1,46 × 1,46 m, debelina 15 cm, pivot 38 cm pod steklom, 1,70 m med pivoti znotraj 4x4 polja, 2,30/2,40 m med polji. Upošteval sem celo sezono (okt–mar) s sončnimi efemeridami za Koster na 5 sekund natančno. Rezultate sem preveril še neposredno z aplikacijo, ujemajo se do minute.

**1. Koliko povečati razmik (X in Y enako)**

| Varnostna reža med paneli | Najmanjši razmik med pivoti | Povečanje glede na 1,70 m |
|---|---|---|
| 0 cm (se ravno dotakneta) | 2,07 m | +37 cm, faktor 1,22 |
| **5 cm** | **2,144 m** | **+44 cm, faktor 1,26** |
| **10 cm** | **2,22 m** | **+52 cm, faktor 1,31** |

Ni torej 1,4x, je pa 1,26–1,31x. Za gradnjo bi vzel 2,15 m (5 cm reže) oziroma 2,22–2,25 m (10 cm reže).

Zakaj toliko: ko je sonce skoraj v zenitu, paneli ležijo skoraj vodoravno, azimutna os pa jih vrti za soncem. Ko je panel obrnjen za 45° glede na mrežo, si sosednja panela kažeta vogale. Pol diagonale je 1,03 m, dva vogala skupaj 2,06 m, kar je več od 1,70 m. Razmik med pivoti mora biti zato vsaj diagonala panela plus reža. Sonce v Kosterju to najslabšo lego dejansko doseže (sredi dneva, ko je sonce na SV ali SZ), zato manjši razmik brez kolizij ne obstaja.

**O 15/20 cm prekrivanja:** simulacija da največ 26 cm prekrivanja (pravokotno na rob soseda), in to vsak dan od 22. 11. do 19. 1. Pod 20 cm je le na začetku in koncu sezone. Ker vogal pride do soseda diagonalno, moraš razmik povečati za √2 × prekrivanje: 26 cm × 1,41 = 37 cm, plus 5 cm reže × 1,41 = 7 cm, skupaj 44 cm.

**2. Samo X (Y ostane 1,70 m)**

Kot si sumil, ne gre. Pri Y = 1,70 m se soseda v smeri S–J zaletavata ne glede na X (53 ur na leto, 83 dni pri 5 cm reže). Kritična lega (panel 45° na mrežo) obrne vogale proti sosedu v obeh smereh hkrati.

**Alternativa z eno osjo, ki deluje:** Y ostane 1,70 m, X se poveča, vsaka druga vrsta pa se zamakne za pol razmika (cik-cak). Potem mora biti X ≥ 2,62 m (5 cm reže) oziroma 2,86 m (10 cm reže). Ta postavitev porabi celo malo manj zemlje kot enakomeren razmik (4,45 m² namesto 4,62 m² na LCP znotraj polja). Ali je zamik vrst za TKM res enostavnejši, pa morajo presoditi oni.

**3. Ostalo, kar je prišlo ven**

- Razmiki med 4x4 polji (2,30/2,40 m) so že zdaj dovolj veliki, tam kolizij ni.
- Pri današnjih 1,70 m in 5 cm reže se paneli zaletavajo 115 dni na leto (25. 10.–16. 2.), do 70 min na dan, v dveh oknih med 11:00 in 13:20 po lokalnem času.
- Vmesne vrednosti ne pomagajo veliko: pri 2,00 m so kolizije še 73 dni (do 13 min na dan), pri 2,10 m še 65 dni (do 4 min). Brez stow strategije gre šele od 2,15 m naprej.
- Stranski učinek, ki je verjetno pomembnejši od samih kolizij: večji razmik zmanjša senčenje med paneli. Letna izguba zaradi senčenja pade s približno 16 % na približno 7 %, kar je okoli 11 % več energije na LCP. Zemljišče na LCP (skupaj z razmaki med polji) zraste za približno 40 %.

**Kaj naj TKM potrdi**

1. Da je obris panela res 1,46 × 1,46 m in da nič ne štrli ven (okvir, nosilci, motor, kabli, vlakna). Vsak dodaten cm širine pomeni 1,4 cm večji razmik. Pomembna je največja razdalja od azimutne osi do katerega koli dela, ki se vrti.
2. Kakšne so realne tolerance postavitve pivotov, sledenja in upogiba. Če je toleranca postavitve ±2 cm na vsakem od dveh sosedov, od 5 cm reže ne ostane skoraj nič. Jaz bi šel na 10 cm, torej 2,22 m.

Podrobno poročilo z grafi, metodo in tabelami (v angleščini) je tukaj: https://claude.ai/artifact/BZjJUNFKsF81QZavdvZtsi

Lp,
Domen
