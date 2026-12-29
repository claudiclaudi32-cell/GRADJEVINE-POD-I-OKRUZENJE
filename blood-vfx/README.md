# Krvavi VFX paket

## Šta je unutra
- `assets/vfx/blood/{slash,impact,directional_spray,dripping,mist}/frame_01..06.png` – 30 kadrova (RGBA)
- `assets/vfx/blood/sheets/` – po jedan sheet (3×2) za svaku animaciju
- `assets/vfx/blood/blood_atlas.png` – zajednički atlas 1024×1024 (ovo koristi kod)
- `assets/vfx/blood/particles/` – 3 kapi isečene iz originala, za fiziku
- `assets/vfx/blood/blood_vfx.json` – kadrovi, FPS, trajanje, petlja, pivot, koordinate u atlasu
- `js/blood-fx.js` – sistem efekata, bez biblioteka, ne zavisi od engine-a
- `preview.html` – test scena (otvara se duplim klikom)

## Korišćenje
```js
import { BloodFX } from './js/blood-fx.js';
const meta = await (await fetch('assets/vfx/blood/blood_vfx.json')).json();
const fx = new BloodFX(meta, { groundY: 0 });          // ili groundHeightAt: (x, z) => y

fx.swing({ position, direction, intensity: 0.5 });     // zamah oružjem
fx.hit({ position, direction, type: 'slash', intensity: 0.7 });   // 'slash' | 'stab' | 'blunt'
// ako si za isti zamah već zvao swing(), dodaj arc: false da se luk ne udvoji

// svaki frejm
fx.update(dt);
const quads = fx.write({ position: camPos, right: camRight, up: camUp }, positions, uvs, alphas);
```
| tip | jačina | šta se pušta |
|---|---|---|
| slash | < 0.45 | zasek + udar |
| slash | 0.45–0.84 | zasek + udar + mlaz |
| stab | < 0.85 | udar + mlaz |
| blunt | ≥ 0.35 | udar + magla (ispod toga samo udar) |
| bilo koji | ≥ 0.85 | finiš: dodaje maglu i kapanje iz rane |

Kapi i tragovi na podu idu uz svaki pogodak. Po efektu se može zadati: `fps, speed, scale, rotation, lifetime, opacity, variation`.
Globalno: `fx.timeScale, fx.sizeScale, fx.opacityScale`.

## Povezivanje sa engine-om (jedan mesh, jedan materijal)
- Napravi dinamički mesh sa `fx.maxQuads` četvorouglova: `positions` (maxQuads×12), `uvs` (×8), `alphas` (×4).
  Indeksi po četvorouglu: `0,1,2, 0,2,3`. Crtaj samo prvih `quads*6` indeksa.
- UV (0,0) je gornji levi ugao atlasa (isključi vertikalno okretanje teksture ako ga engine radi sam).
- Tekstura u premultiplied alpha; shader: `boja = tekstura * alpha`; blend: `ONE, ONE_MINUS_SRC_ALPHA`.
- Depth test uključen, depth write isključen, bez backface culling-a, bez frustum culling-a za ovaj mesh.
- Crtaj posle neprovidne geometrije.

## Ograničenja
- Originalni kadrovi su mali (oko 100–200 px), pa krupni planovi deluju mekše. Za oštrije treba atlas veće rezolucije.
- Kapi na podu koriste ravan pod ili `groundHeightAt`; ne sudaraju se sa telima i zidovima.
- Još nije povezano sa tvojom igrom i nije mereno na telefonu.
