# Japanski hram: izveštaj o sceni

## Fajlovi
| Fajl | Sadržaj |
|---|---|
| `Japanese_Temple_Environment_GLB.zip` | Sadrži `Japanese_Temple_Environment.glb` (53,9 MB): cela scena, teksture ugrađene, bez spoljnih fajlova |
| `Japanese_Temple_Environment.blend` | Editabilni Blender projekat |
| `textures.zip` | Teksture za `.blend`. Raspakuj pored njega, tako da nastane folder `tex` |

Koordinate u GLB-u zaokružene su na oko 1 mm da bi se fajl bolje kompresovao.

## Dimenzije
| Deo | Širina × dubina |
|---|---|
| Detaljno dvorište (od zidova do mosta) | oko 35 × 36 m |
| Podloga terena | 72 × 62 m |
| Cela scena sa dalekom šumom | 85,4 × 63,2 m, visina 24,7 m |

Dvorište je malo dublje od predloženih 25–35 m. Spoljni prsten je pozadina koja zatvara horizont.

## Geometrija
- **822.424 trougla**, 995.343 temena
- 125 mesheva (oko 130 draw call-ova izmereno u three.js), 43 materijala
- 24 point svetla, 2 direkciona, 1 kamera (`ReferenceView`, ugao sa reference)

| Celina | Trouglovi |
|---|---|
| Vodopad i stene | 201.810 |
| Bambus i daleka šuma | 177.856 |
| Tlo, trava, biljke, popločavanje | 94.054 |
| Spoljni teren | 91.646 |
| Trešnja i latice | 75.242 |
| Zidovi i kapija | 70.716 |
| Hram i stepenice | 68.280 |
| Most | 20.868 |
| Rekviziti i gong | 14.892 |
| Voda | 7.060 |

## Teksture
- 62 slike: 26 × 1024², 22 × 512², 14 manjih
- 15,7 MB u fajlu
- GPU memorija sa mipmapama: **oko 174 MiB** nekompresovano (RGBA8), oko 44 MiB sa BC7 kompresijom

## Provere
- Khronos glTF validator: **0 grešaka**. 77 upozorenja su ista vrsta (tangente nisu upisane, viewer ih sam računa), a 13 napomena su neiskorišćene UV koordinate.
- Ponovni uvoz u Blender 5.3: 125 mesheva, 822.424 trougla, sve 62 slike prisutne.
- Učitan u three.js (WebGL, headless Chrome) bez grešaka.
- Provera povezanosti čvrstih delova (bez lišća, vode i efekata): nijedan ne lebdi.

## Ograničenja
- **Nebo, magla i sjaj lampiona nisu u GLB-u.** glTF ih ne podržava; podešavaju se u engine-u. Magla i sjaj na mojim renderima dodati su samo pri renderovanju.
- **Voda i vodopad su statični.** Za animaciju treba pomerati UV koordinate u engine-u.
- **Nema kolizionih mesheva, navmesh-a ni posebnih LOD modela.** Samo je daleka šuma rađena sa manje detalja.
- **Lišće i cvetovi su ravne kartice sa providnošću**, što se vidi iz velike blizine.
- **Teksture su proceduralne**, pa su jednostavnije od oslikane reference.
- **24 point svetla su previše za mobilne uređaje.** Tamo ih treba ispeći u teksture ili smanjiti.
- **Prednja strana (odakle gleda referentna kamera) ostavljena je niska**, da ne zaklanja pogled.

## Uvoz u Blender
Pri uvozu GLB-a izaberi **Lighting Mode → Unitless**. Sa podrazumevanim „Standard“ lampe će biti gotovo nevidljive.

## Poreklo sadržaja
Geometriju i teksture generisale su moje skripte. Nisu korišćeni tuđi asseti ni plaćeni servisi.
