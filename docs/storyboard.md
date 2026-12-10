# Storyboard

Le Storyboard sert à faire un petit film plan par plan, avec les **mêmes personnages, objets et lieux** d'un plan à l'autre. Il s'ouvre depuis l'accueil, dans la section **Workflows**.

Le principe :

1. Tu donnes une fois les **ingrédients** (personnages, objets, lieux) avec leurs photos.
2. Tu écris tes **plans**, une phrase chacun.
3. L'app fait une **image** par plan. Tu gardes celles qui te plaisent.
4. Chaque image validée devient un **clip**.
5. Tu ajoutes si tu veux des **effets** : rallonger, refaire un morceau, autre angle, élargir, 4K…
6. Tu **envoies tout sur une timeline**, dans l'ordre, pour le montage.

Le storyboard est enregistré tout seul. Il est toujours là quand tu relances l'app.

---

## 1. Les ingrédients

À gauche, **Ingredients** : un ingrédient par personnage, objet ou lieu.

- **Nom** : par exemple « Élise », « la voiture rouge », « l'appartement ».
- **Photos** : jusqu'à 10. Pour un personnage, l'idéal est de face, de 3/4 et de profil.
- **Description** : une phrase courte, par exemple « une femme d'une trentaine d'années, taches de rousseur, cheveux bruns ondulés ».

### Faire des vues 3/4 et profil à partir d'une seule photo

Sous les photos d'un ingrédient, la ligne **Make more angles** :

1. Choisis la photo de départ, de préférence de face (**Photo 1**, **Photo 2**…).
2. Choisis le nombre de nouvelles vues (de 1 à 6 ; 3 par défaut).
3. Clique sur **Make views**.

L'app fait une courte vidéo de 5 s où le personnage tourne lentement la tête, de face jusqu'au profil. Elle prend ensuite des images le long de cette vidéo et les **ajoute toute seule** aux photos de l'ingrédient. Avec 3 vues, tu obtiens un 3/4 léger, un 3/4 marqué et un profil.

Si l'ingrédient a déjà 10 photos, il n'y a plus de place : enlève d'abord les photos en trop.

---

## 2. Les réglages communs

- **Style and setting for every shot** : le style et le décor communs à tous les plans, par exemple « cinématographique, lumière chaude du soir, un appartement parisien ».
- **Aspect ratio** : le format du film (16:9, 9:16, 1:1, 21:9…).
- **Resolution** : 720p par défaut. C'est un bon compromis, et tu peux passer en 4K à la fin avec un effet.

---

## 3. Les plans

**Add shot** ajoute un plan. Pour chacun :

- Écris **ce qui se passe**, par exemple « Elle ouvre la porte de l'appartement et sourit ».
- Choisis sa **durée**.
- Les flèches déplacent le plan ; tu peux aussi le **dupliquer** ou le **supprimer**.
- **In this shot:** coche les ingrédients présents dans ce plan. Au maximum 10 photos sont envoyées par plan, tous ingrédients compris.

### Les boutons d'un plan

| Bouton | Ce qu'il fait |
| --- | --- |
| **Make image** / **New image** | Fait l'image du plan avec les ingrédients cochés. |
| **Approve** | Valide l'image. Seuls les plans validés deviennent des clips. |
| **Make clip** / **New clip** | Fait le clip à partir de l'image validée. |
| **Make HDR** | Fait une version HDR du clip final (voir plus bas). |

Les boutons du haut font la même chose pour tous les plans d'un coup : **Make images**, **Make clips of approved shots**, **Make HDR versions** et **Send to timeline**.

Si tu refais l'image d'un plan, sa validation est retirée et son ancien clip est marqué comme périmé.

### Les options d'un plan (menu « Options »)

- **Extra ingredients for this shot only** : des photos en plus pour ce plan seulement, par exemple un objet ou un lieu qui n'apparaît qu'ici.
- **LoRAs** : un style (pâte à modeler, peinture…), un mouvement de caméra ou tes propres LoRAs. Tu peux en cumuler plusieurs.
  - **Image too** applique aussi le style à l'image, pas seulement au clip.
  - La force se règle de 0 à 2. Trop forte, elle peut abîmer l'image ; garde autour de 1.
- **Image** :
  - des détails pour l'image seulement (cadrage, pose) ;
  - **Likeness**, la ressemblance : 1,35 par défaut. Monte-la si le visage change, baisse-la si un style doit prendre le dessus ;
  - **Seed**, pour refaire exactement la même image ;
  - **Show the face** : décoche-la pour un plan où le visage ne se voit pas (de dos, dans l'ombre). Sinon le prompt demande un visage bien visible et le personnage se retourne ;
  - **Or use my own image** : utiliser ta propre image à la place.
- **Clip** :
  - ce qui bouge pendant le clip ;
  - **Model**, **Camera** (travelling, grue…), **FPS**, **Resolution** et **Seed** ;
  - **End on the next shot's image** : le clip finit exactement sur l'image du plan suivant, pour un raccord invisible ;
  - **Voice** : une piste de voix. Les lèvres suivent la voix et le clip dure aussi longtemps qu'elle.
- **Avoid** : ce qu'il faut éviter dans ce plan.

---

## 4. Les effets (« Effects after the clip »)

Chaque plan peut avoir une **chaîne d'effets**. Ils s'appliquent l'un après l'autre sur le clip fini, chacun sur le résultat du précédent, et la timeline reçoit le dernier.

- **Ajouter un effet** : le menu **+ Add an effect…**.
- **Changer l'ordre** : les flèches haut et bas. **Supprimer** : la croix.
- **Télécharger** : si un effet indique *Not downloaded*, clique sur **Download**.
- **Effet raté** : **Try again** le relance, avec ceux qui le suivent.
- **Texte d'un effet** : il est pris en compte quand tu quittes la case (ou quand tu appuies sur Entrée). L'effet et ceux qui le suivent se refont alors.

| Effet | Ce qu'il fait | Réglages |
| --- | --- | --- |
| **Extend: add seconds after** | Rallonge le plan à la fin. | Secondes ajoutées (2 à 20), et ce qui se passe ensuite. |
| **Extend: add seconds before** | Rallonge le plan au début. | Secondes ajoutées, et ce qui se passe avant. |
| **Retake: redo a part** | Refait un morceau du plan. | À partir de quelle seconde, sur combien de secondes (2 à 10), et ce qui se passe à la place. |
| **Camera angle** | Le même moment filmé d'ailleurs (deuxième caméra). | Côté, hauteur, distance. |
| **Widen the frame (outpainting)** | Élargit l'image en inventant ce qu'il y a autour. | Place ajoutée à gauche, à droite, en haut et en bas (+10 % à +100 %), et ce qui remplit la nouvelle zone (facultatif). |
| **Clean Plate** | Enlève les gens et les voitures du décor. | Texte facultatif. |
| **Water** | Ajoute de la pluie, une rivière, des éclaboussures. | L'eau que tu veux ; sinon une pluie légère. |
| **Day to Night** | Passe la scène de nuit. | Texte facultatif, par exemple « pleine lune ». |
| **Colorization** | Met en couleurs une image en noir et blanc. | Les couleurs, facultatif. |
| **Restore** | Restaure une image abîmée. | — |
| **Deblur** | Rend l'image nette. | — |
| **Decompression** | Enlève les défauts de compression. | — |
| **Refine Details** | Affine les détails (peau, tissus). | — |
| **Upscale to 4K** | Passe le clip en 4K (2160p). | — |

### Dans quel ordre ?

1. D'abord ce qui change l'histoire : **Extend** et **Retake**.
2. Ensuite ce qui change le cadre : **Camera angle** et **Widen the frame**.
3. Puis les retouches : Clean Plate, Water, Day to Night, Colorization, Restore, Deblur, Decompression, Refine Details.
4. **Upscale to 4K en dernier.** Extend, Retake et Widen ne marchent que jusqu'à 1080p.

### Conseils

- **Camera angle** : les petits mouvements marchent le mieux (« slightly to the right », « closer »). Pour un grand mouvement, ajoute l'effet deux fois de suite. Les vues de dos ne sont pas possibles.
- **Widen the frame** : +15 % à gauche et à droite transforme un 16:9 en format cinéma (environ 21:9). Les très grands agrandissements sont plus difficiles à remplir.

---

## 5. HDR et timeline

- **Make HDR** fait une version HDR du clip final de chaque plan. Ensuite, la timeline prend automatiquement les versions HDR. Il faut le modèle **LTX 2.3** (à télécharger dans les réglages) ; sinon l'app le dit. Le HDR passe en dehors de la file d'attente : il attend que la carte graphique soit libre.
- **Send to timeline** met les clips finis sur une timeline, dans l'ordre des plans, puis ouvre le montage. Si certains plans n'ont pas encore de clip, l'app demande si tu veux envoyer les autres.
- **New storyboard** repart de zéro. Les images et clips déjà faits restent dans tes assets.

---

## 6. Ce que l'app télécharge

- **Ingredients** (l'outil qui garde les personnages identiques) : demandé à l'ouverture du Storyboard. Il faut être connecté à Hugging Face.
- **Effets IC-LoRA** (Camera angle, Widen, Clean Plate, Water, Day to Night, Colorization, Restore, Deblur, Decompression, Refine Details / 4K) : chacun se télécharge la première fois que tu l'ajoutes.
- **Extend** et **Retake** : rien à télécharger, ils utilisent le modèle LTX.
- **HDR** : le modèle LTX 2.3.

---

## 7. Le Storyboard depuis un assistant IA (MCP)

Le serveur MCP de LTX Desktop (`mcp-server/`) permet à un assistant IA, comme Claude, de faire un storyboard. Il passe par la même file d'attente que l'app : chaque outil met un travail dans la file et rend tout de suite un **numéro de génération**. Le suivi se fait ensuite avec `ltx_queue_status`.

### Plan par plan

| Outil | Ce qu'il fait |
| --- | --- |
| `ltx_storyboard_image` | Fait l'image d'un plan à partir des photos des ingrédients (0 à 10), de leur description, du plan et du style. Sans photo, c'est une image faite à partir du texte seul (plan + style), au format du film. `show_face=false` pour un plan où le visage ne se voit pas. `loras` : les LoRAs du plan (celles avec `on_image` touchent aussi l'image). |
| `ltx_storyboard_views` | Fait la vidéo de rotation d'un personnage à partir d'une photo. |
| `ltx_storyboard_take_views` | Prend les vues (3/4, profil) dans cette vidéo et rend les chemins des images. |
| `ltx_storyboard_clip` | Fait le clip d'un plan à partir de son image, avec une image de fin facultative pour un raccord. `loras` : jusqu'à 4 LoRAs cumulées. `voice_path` : une voix, les lèvres la suivent (sans LoRA ni image de fin). |
| `ltx_storyboard_effect` | Applique un effet à un clip : extend, retake, camera-angle, outpaint, clean-plate, water, day-to-night, colorization, restore, deblur, decompression, refine-details, upscale-4k. |
| `ltx_queue_status` | Donne l'état des générations et, une fois finies, le chemin des fichiers. Sans numéro, montre ce qui tourne et ce qui attend. |
| `ltx_queue_cancel` | Annule une génération. |

Un enchaînement type :

1. `ltx_storyboard_views` sur la photo de face, puis `ltx_storyboard_take_views` sur la vidéo obtenue.
2. `ltx_storyboard_image` pour chaque plan, avec toutes les photos.
3. `ltx_storyboard_clip` sur chaque image retenue.
4. `ltx_storyboard_effect` autant de fois que voulu, chaque effet sur le résultat du précédent.

### Tout un film, à partir d'un manifeste

Le manifeste est le fichier `ingredients.json` du film, avec en plus une liste `shots` :

```json
{
  "film": "Le Gardien du Phare",
  "style": "Cinematic, stormy Breton coast, 1920s.",
  "aspect_ratio": "16:9",
  "resolution": "720p",
  "ingredients": [
    { "id": "gardien", "name": "Le gardien", "description": "A weathered lighthouse keeper...",
      "photos": ["ingredients/gardien/01-visage-face.png"], "shots": ["03", "05"] }
  ],
  "shots": [
    { "id": "03", "description": "He climbs the spiral stairs.", "duration": 5,
      "image_details": "Seen from behind.", "motion": "He climbs slowly.",
      "camera_motion": "none", "show_face": false,
      "effects": [{ "effect": "upscale-4k" }] }
  ]
}
```

- Les photos sont données par rapport au dossier du manifeste.
- Un plan prend les ingrédients dont la liste `shots` le cite. Il peut aussi donner sa propre liste `ingredients`.
- Les durées possibles sont 3, 4, 5, 6, 8 et 10 secondes. Une autre durée est arrondie à la plus proche (7 s donne 8 s), et l'outil le signale.
- Un effet prend les mêmes réglages que `ltx_storyboard_effect` : `text`, `seconds`, `start_seconds`, `azimuth`, `room_left`…

| Outil | Ce qu'il fait |
| --- | --- |
| `ltx_storyboard_load` | Envoie le storyboard du film à l'app. À l'ouverture de l'écran Storyboard (ou quand la fenêtre revient au premier plan), l'app demande si elle doit remplacer le storyboard actuel. Ensuite, HDR et **Send to timeline** se font dans l'app. |
| `ltx_storyboard_run` | Lance une étape pour les plans choisis (`"02-05"`, `"03"`, `"02,07"` ou tous) : `images`, `clips` ou `effects`. |
| `ltx_storyboard_collect` | Demande à la file où en est chaque travail et note les fichiers obtenus. |

Le suivi est écrit dans `<nom>.state.json`, à côté du manifeste. Pour chaque plan, il garde le numéro de génération de chaque travail et le fichier obtenu.

- Un plan déjà en cours ou réussi n'est jamais relancé, sauf avec `force=true`.
- Les clips partent de l'image notée `approved_image` dans ce fichier : écris-y le chemin de l'image choisie pour valider un plan.
- Les effets passent un par un : chaque appel à `effects` lance l'effet suivant de chaque plan, sur le résultat du précédent.

Exemple : `run images "02-05"`, puis `collect` ; noter `approved_image` ; `run clips "02-05"`, puis `collect` ; `run effects`, puis `collect`, à répéter tant qu'il reste des effets.

Les fichiers sont donnés par leur chemin sur l'ordinateur ; le serveur MCP les ajoute lui-même aux assets de l'app. L'installation du serveur MCP est décrite dans [mcp-server/README.md](../mcp-server/README.md).

> Attention : un serveur de test lancé sur le même dossier de données que l'app partage sa file d'attente. L'app peut alors prendre un travail et le lancer avec sa propre version. Ferme l'app pendant ce genre de test.
