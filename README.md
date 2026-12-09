# SoundReactive - T-SNE - Noise - MNIST

Visualisation générative en p5.js : des chiffres manuscrits MNIST sont projetés en 3D par un t-SNE, puis rendus par des milliers de particules néon qui suivent un flux de bruit de Perlin. Le son (micro ou fichier audio) pilote le mouvement : calme, les particules se cristallisent en îlots, un par chiffre ; agité, elles partent en torrents et en tourbillons.

## Lancer

Le t-SNE tourne dans un Web Worker, qui ne démarre pas depuis `file://`. Il faut donc servir le dossier avec un petit serveur local, par exemple l'extension **Live Server** de VS Code (« Go Live »), puis ouvrir `index.html`.

Au premier chargement, le sprite MNIST (environ 10 Mo) est téléchargé, puis le t-SNE se forme en direct.

## Fonctionnement

1. **Données** : `N_POINTS` images MNIST (28×28 pixels, soit 784 dimensions).
2. **t-SNE 3D** (`tsne-worker.js`) : ACP, plus proches voisins, puis t-SNE exact itératif, calculé dans un Web Worker pour ne pas bloquer l'animation.
3. **Particules** (`sketch.js`) : chaque image porte plusieurs particules, attirées vers sa position sur la carte et emportées par un flux de Perlin 3D.
4. **Rendu** : projection perspective faite à la main sur un canvas 2D, avec traînées, bloom, profondeur et murs qui suivent la fenêtre.
5. **Son** : volume, attaques et 10 bandes de fréquences (une par chiffre) analysés en Web Audio. L'agitation de la musique décide de l'état de l'essaim.

## Commandes

| Geste ou touche | Action |
|---|---|
| Glisser | Tourner la caméra |
| Molette | Zoom |
| Clic | Explosion |
| Déposer un fichier audio | Le jouer en boucle et réagir au son |
| [M] | Micro on / off |
| [F] | Mode spectre (une bande par chiffre) ou volume global |
| [P] | Lecture / pause du fichier audio |
| [←] [→] | Reculer / avancer de 10 s dans le fichier audio |
| [D] | Afficher les vraies images MNIST |
| [B] | Murs on / off |
| [Espace] | Pause du cycle dissolution / cristallisation |
| [R] | Nouveau tirage d'images |
| [S] | Capture PNG |

Avec un fichier audio, un lecteur apparaît en haut à gauche : boutons reculer, lecture/pause et avancer, et une barre de progression sur laquelle on peut cliquer ou glisser.

## Réglages

Tous les réglages sont en haut de `sketch.js`, rangés par ordre alphabétique et commentés. Les principaux :

| Réglage | Rôle |
|---|---|
| `N_POINTS` | Nombre d'images MNIST (le t-SNE exact coûte N²) |
| `PARTICLES_PER_POINT` | Particules par image |
| `FLOW_TYPE` | `'perlin'` (flux d'origine) ou `'curl'` (flux incompressible en couches) |
| `COHESION`, `COHESION_RADIUS` | Garde les chiffres en rivières de couleur quand l'essaim se disperse |
| `ANTI_CLUMP`, `CLUMP_LIMIT` | Écarte les particules des zones saturées (moins de blanc brûlé) |
| `DITHER` | Tramage blue noise contre les paliers des dégradés sombres |
| `SOUND_*` | Sensibilité et réactions au son |
| `WALLS`, `WALL_BOUNCE` | Rebond sur les bords de l'écran |

## Technique

- [p5.js](https://p5js.org/) 1.11.1, chargé depuis un CDN
- Données MNIST : sprite et étiquettes hébergés par Google (`storage.googleapis.com/learnjs-data`)
- Aucune dépendance à installer
