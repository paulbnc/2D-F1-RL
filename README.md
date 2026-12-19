# 2D-F1-RL

**Une Formule 1 en 2D qui apprend à piloter seule sur des circuits qu'elle n'a jamais vus.**
Le simulateur, la génération des circuits et l'apprentissage par renforcement (DQN) sont écrits en PyTorch, sans moteur de jeu ni bibliothèque de RL.

<p align="center">
  <img src="docs/ia.gif" width="420" alt="L'IA boucle un circuit inédit, avec ses rayons et son compteur de vitesse">
  <br>
  <em>L'IA termine un circuit absent de son entraînement (vitesse ×2). En bleu, ce qu'elle voit.</em>
</p>

Entraînée environ 9 minutes sur le CPU d'un Mac, puis testée sur des circuits inédits :

| Circuits de test | Arrivées | Avancée moyenne | Temps moyen à l'arrivée |
|---|---|---|---|
| 200 circuits `maze`, le type vu à l'entraînement | **68,5 %** | 92 % | 34,6 s |
| 100 circuits `walker`, un type **jamais vu** | **37 %** | 55 % | 36,3 s |

## Sommaire

1. [Motivation](#1-motivation)
2. [Essayer](#2-essayer)
3. [Générer le monde](#3-générer-le-monde)
4. [La voiture](#4-la-voiture)
5. [Ce que voit et fait l'IA](#5-ce-que-voit-et-fait-lia)
6. [Le DQN](#6-le-dqn)
7. [Résultats et limites](#7-résultats-et-limites)
8. [Architecture du code](#8-architecture-du-code)

---

## 1. Motivation

Une IA entraînée sur un seul circuit peut l'apprendre par cœur : « à la 3ᵉ seconde, tourner à gauche ». Elle ne sait pas conduire, elle récite.

Pour l'obliger à **piloter**, il faut lui donner sans cesse des circuits nouveaux. C'est ce qui a guidé tout le projet :

- **un générateur de circuits**, parce qu'on ne peut pas en dessiner des milliers à la main ;
- **un simulateur par lots**, parce que l'IA a besoin de beaucoup d'essais : 32 voitures roulent en parallèle, chacune sur son circuit ;
- **une vision locale**, parce qu'une IA qui ne voit que la route devant elle ne peut pas mémoriser un plan.

## 2. Essayer

Testé avec Python 3.14 sur macOS. L'interface utilise `tkinter`, fourni avec la plupart des installations de Python.

```bash
git clone https://github.com/paulbnc/2D-F1-RL.git
cd 2D-F1-RL
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

| Commande | Effet |
|---|---|
| `python -m game.human_run` | Piloter soi-même, seul ou **contre un modèle entraîné** (champ `opponent`) |
| `python main.py` | Régler et lancer un entraînement, avec un GIF par époque |
| `python main.py --console` | Entraîner sans fenêtre, avec les réglages de [`RL/config.py`](RL/config.py) |

En jeu : flèches pour piloter, `espace` pour recommencer, `n` pour un nouveau circuit, `Échap` pour le menu.

---

## 3. Générer le monde

![Huit circuits walker en haut, huit circuits maze en bas](docs/circuits.png)
<p align="center"><em>En haut le profil <code>walker</code>, en bas le profil <code>maze</code>. Départ en vert, arrivée en rouge.</em></p>

Un bon circuit doit être **varié**, **roulable** (pas de virage impossible) et **sans ambiguïté** : la route ne se touche jamais, il n'y a donc qu'un seul trajet possible. Sans cette dernière règle, l'IA pourrait couper d'un tronçon à l'autre.

Un circuit est une image de 1024 × 1024 pixels, soit 341 m de côté : 0 pour la route, 1 pour l'herbe. Dans la suite, $w$ est la demi-largeur de la route (20 px), $c$ l'herbe minimale entre deux tronçons (16 px) et $\delta$ la longueur d'un pas du tracé (2 px). Deux tronçons restent séparés si leurs axes sont distants d'au moins

```math
R = 2w + c = 56 \text{ px}
```

Deux générateurs respectent cette règle de deux façons opposées : `walker` la **vérifie** à chaque pas, `maze` l'obtient **par construction**.

### 3.1 `walker` : un marcheur qui s'évite lui-même

**L'idée :** lâcher un marcheur depuis un bord, le laisser errer, et dessiner la route derrière lui.

![Les étapes du profil walker](docs/walker_etapes.png)

#### Des virages qui durent

**Pourquoi ?** Tirer un virage au hasard à chaque pas donne un tremblement, pas une route. Il faut que la courbure ait de la **mémoire**.

La courbure $\kappa_t$ suit donc un processus autorégressif, la version discrète d'un processus d'Ornstein-Uhlenbeck :

```math
\kappa_{t+1} = \rho\,\kappa_t + \sqrt{1-\rho^2}\;\sigma\,\varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0,1)
```

- $\rho = 0{,}995$ règle la durée des virages : environ $1/(1-\rho) = 200$ pas, soit 400 px ;
- $\sigma$ règle leur intensité. Le facteur $\sqrt{1-\rho^2}$ garde une variance de $\sigma^2$ quel que soit $\rho$ : on peut donc régler **durée et intensité séparément**.

#### Des virages prenables

**Pourquoi ?** Une F1 ne tourne pas sur place. Le changement de cap par pas est borné, ce qui garantit un rayon d'au moins $r = 90$ px (30 m) :

```math
|\Delta\theta_t| \le \frac{\delta}{r}, \qquad \theta_{t+1} = \theta_t + \Delta\theta_t, \qquad p_{t+1} = p_t + \delta\,(\cos\theta_{t+1}, \sin\theta_{t+1})
```

#### Ne jamais se toucher, sans tout recalculer

**Pourquoi ?** Comparer chaque nouveau point à tous les anciens coûterait de plus en plus cher. On garde plutôt une **carte de tampons** : pour chaque pixel $u$, le premier pas $i$ où le tracé est passé à moins de $R$.

```math
S(u) = \min \lbrace\, i : \lVert p_i - u \rVert \le R \,\rbrace
```

Savoir si un point est trop près du tracé ne demande plus qu'**une lecture dans l'image**. Un point atteint au pas $t$ est interdit si $S(u) < t - \text{lag}$.

Le décalage $\text{lag}$ évite une fausse alerte : les points récents sont forcément proches. Sur un arc de rayon $r$, deux points séparés de $n$ pas sont distants de $2r\sin(n\delta/2r)$. On ignore donc juste assez de pas pour que cette distance dépasse $R$ :

```math
\text{lag} = \left\lceil \frac{2r}{\delta} \arcsin\!\left(\frac{R+\delta}{2r}\right) \right\rceil + 1 = 31 \text{ pas}
```

#### Regarder devant

**Pourquoi ?** Avec un rayon de braquage limité, voir le mur un pas avant l'impact, c'est trop tard. Le marcheur teste 15 virages possibles sur 120 pas d'avance, puis prend le virage **libre** le plus proche de celui qu'il voulait :

```math
k^\star = \arg\min_{k \text{ libre}} \left| \Delta\theta_k - \Delta\theta^{\text{voulu}}_t \right|
```

#### Sortir, ou recommencer

Après 1500 pas, le marcheur est attiré vers le bord le plus proche et sort : c'est l'arrivée. S'il s'enferme, le circuit est jeté et on recommence. Environ 4 marcheurs sur 10 réussissent.

### 3.2 `maze` : un chemin dans un labyrinthe

**Pourquoi un second générateur ?** `walker` fait de belles courbes, mais il est lent : chaque pas dépend du précédent. Sur nos mesures, un lot de 25 circuits `walker` prend plus de 20 s, contre environ 5 s pour 50 circuits `maze`. Pour changer de circuits à chaque époque, il fallait plus rapide.

![Les étapes du profil maze](docs/maze_etapes.png)

#### Un seul chemin, garanti par les maths

On pose une grille de 8 × 8 points espacés de $s = 128$ px. Un **labyrinthe parfait** sur cette grille est un *arbre couvrant* : il relie tous les points sans former de boucle. Entre deux points d'un arbre, il existe **un et un seul chemin**. C'est exactement la propriété voulue.

**Comment le tirer sans biais ?** L'algorithme de Wilson tire un arbre uniformément parmi tous ceux possibles. Et il a une conséquence très pratique : le chemin entre deux points y suit la même loi qu'une **marche aléatoire dont on efface les boucles**. Inutile de construire l'arbre entier :

1. on marche au hasard du départ $u$ jusqu'à l'arrivée $v$, tous deux au bord de la grille ;
2. pour chaque point visité, on ne retient que la **dernière sortie** ;
3. on suit ces sorties depuis $u$ : le chemin arrive à $v$ sans jamais se croiser.

Ça marche parce qu'après sa dernière sortie, la marche ne revient plus sur un point : les flèches ne peuvent donc pas former de cycle.

#### Arrondir les angles

**Pourquoi ?** Le chemin obtenu tourne à angle droit, ce qui est impossible à prendre. On le passe dans une moyenne glissante de longueur $s$ :

```math
\tilde p_i = \frac{1}{k} \sum_{m=0}^{k-1} p_{i - \lfloor k/2 \rfloor + m}, \qquad k = \lceil s / \delta \rceil
```

Les lignes droites restent droites, et chaque coin devient un arc de parabole (une B-spline quadratique). Son rayon le plus serré se calcule exactement :

```math
r_{\text{coin}} = \frac{s}{2\sqrt 2} \approx 0{,}35\,s \approx 45 \text{ px}
```

Et comme deux tronçons voisins sont espacés de $s = 128 \ge R = 56$, la route ne se touche **par construction**, sans aucune vérification. Seuls les chemins trop courts (moins de 20 points) sont rejetés.

> Les calculs détaillés (lag, rayon des coins, sortie de l'image) sont dans [`game/objects/circuit.md`](game/objects/circuit.md).

---

## 4. La voiture

**Pourquoi pas un simple point qui avance ?** Si freiner et tourner étaient gratuits, il n'y aurait rien à apprendre. Le pilotage naît d'une contrainte : **les pneus ont une adhérence limitée, partagée entre tourner et freiner**.

La voiture suit un modèle bicyclette. Pour une vitesse $v$, un braquage $\phi$ et un empattement $\ell$, les accélérations demandées aux pneus sont

```math
a_{\text{lat}} = \frac{v^2 \tan\phi}{\ell}, \qquad a_{\text{long}} = \text{accélérateur ou frein}
```

Les pneus ne peuvent pas fournir plus que leur adhérence, qui augmente avec l'appui aérodynamique. Si la demande dépasse, les deux composantes sont réduites dans la même proportion :

```math
\sqrt{a_{\text{lat}}^2 + a_{\text{long}}^2} \;\le\; g_0 + k\,v^2
```

En pratique : freiner fort en plein virage fait **tirer tout droit**. Il faut freiner avant, comme en vrai.

Les réglages visent les ordres de grandeur d'une F1 : 0 à 100 km/h en 2,3 s, 300 à 100 km/h en 1,4 s, 340 km/h en pointe. La partie s'arrête dès qu'un coin de la voiture quitte la route.

---

## 5. Ce que voit et fait l'IA

<img src="docs/rayons.png" width="300" align="right" alt="Les rayons de la voiture">

### Voir : 15 rayons et une vitesse

**Pourquoi pas l'image du jeu ?** Parce qu'une image, c'est des centaines de milliers de nombres, presque tous de l'herbe. Il faudrait un gros réseau rien que pour y retrouver la route.

L'IA reçoit directement l'essentiel, **16 nombres entre 0 et 1** : la distance au bord de la piste dans 15 directions, sur un demi-cercle devant elle, et sa vitesse. Un petit réseau suffit alors, et il tourne sur CPU.

Cette vision est aussi **locale** : l'IA ne sait pas où elle est sur le circuit. Elle ne peut donc pas l'apprendre par cœur.

<br clear="right">

### Agir : 15 commandes

Un DQN choisit parmi un nombre fini d'actions. On croise 3 positions de pédale (frein, rien, accélérateur) et 5 positions de volant. L'IA décide 15 fois par seconde et garde sa commande pendant 4 pas de simulation : décider à chaque pas coûterait plus cher et rendrait l'effet d'une action presque invisible.

### Récompenser : aller loin, et vite

**Pourquoi pas juste « +1 à l'arrivée » ?** Une voiture qui conduit au hasard n'arrive jamais : elle ne recevrait jamais rien, et n'apprendrait rien. On récompense donc chaque pixel parcouru $d_t$ :

```math
r_t = \left(0{,}01 + 0{,}02\,\frac{v_t}{v_{\max}}\right) d_t \;-\; 0{,}01 \;-\; \mathbf{1}_{\text{sortie}} \;+\; \mathbf{1}_{\text{arrivée}}
```

**Le piège de la vitesse.** Récompenser simplement $v_t$ ne sert à rien : la somme des vitesses redonne la distance, qu'on roule vite ou non.

```math
\sum_t v_t\,\Delta t = \text{distance}, \qquad \text{alors que} \qquad \sum_t v_t\,d_t \approx \int v\,\mathrm{d}s \ \text{ augmente avec la vitesse}
```

D'où le produit $v_t \times d_t$ : à distance égale, la voiture la plus rapide gagne plus. Le $-0{,}01$ par décision évite, lui, que l'IA reste garée au départ pour ne pas risquer la sortie.

---

## 6. Le DQN

### L'idée

On cherche $Q(s, a)$ : le total des récompenses futures si l'on joue l'action $a$ dans la situation $s$, puis au mieux. Une fois $Q$ connue, piloter est simple : **prendre l'action de plus grande valeur**.

Cette fonction vérifie l'équation de Bellman : la valeur d'une action, c'est la récompense immédiate plus la valeur de la meilleure suite.

```math
Q^\star(s, a) = \mathbb{E}\left[\, r + \gamma \max_{a'} Q^\star(s', a') \,\right]
```

$\gamma = 0{,}98$ fixe l'horizon : environ $1/(1-\gamma) = 50$ décisions, soit un peu plus de 3 secondes. C'est à peu près le temps de voir un virage, de freiner et de le passer.

### La loss

$Q$ est approchée par un petit réseau de neurones (2 couches de 128) de paramètres $\theta$. On l'entraîne à vérifier l'équation de Bellman sur les transitions $(s, a, r, s')$ vécues :

```math
\mathcal{L}(\theta) = \mathbb{E}\left[\left( r + \gamma\,(1 - \text{fin})\,\max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta) \right)^2\right]
```

Chaque ingrédient répond à un problème précis :

| Ingrédient | Sans lui |
|---|---|
| **Replay buffer** : on stocke 100 000 transitions et on apprend sur 256 tirées au hasard | Des images successives se ressemblent : le réseau n'apprendrait que le virage en cours et oublierait les autres |
| **Réseau cible** $\theta^-$ : une copie figée, rafraîchie tous les 500 pas de gradient | La cible bougerait en même temps que la prédiction, et l'apprentissage peut osciller |
| **Terme** $(1 - \text{fin})$ | Une voiture sortie de piste garderait un avenir imaginaire |
| **Exploration** $\varepsilon$ : une action au hasard avec probabilité $\varepsilon$, de 100 % à 2 % | L'IA répéterait sa première idée sans jamais découvrir mieux |

### Des circuits qui changent de plus en plus vite

**Pourquoi ?** Changer de circuit trop tôt noie une IA qui ne sait pas encore tourner. Ne jamais en changer l'invite à mémoriser. L'intervalle entre deux générations dépend donc de son avancée moyenne $p$ sur le circuit :

```math
\text{intervalle} = 20^{\,1-p} \text{ époques}
```

Soit 20 époques au début, 4 à mi-parcours, et de nouveaux circuits à **chaque** époque dès 87 % d'avancée. Si l'IA régresse, le rythme ralentit de lui-même.

---

## 7. Résultats et limites

![Courbes d'un entraînement de 200 époques](docs/courbes.png)

**Comment lire ces courbes.** L'IA plafonne pendant une cinquantaine d'époques, puis comprend les virages : les arrivées décollent. La **loss monte** en même temps, et c'est normal en DQN : plus l'IA va loin, plus les valeurs à prédire sont grandes. Pour juger un modèle, on regarde l'avancée et les arrivées, pas la loss.

**Ce qui ne marche pas encore :**

- **Environ 3 voitures sur 10 sortent** sur des circuits inédits du type connu, et 6 sur 10 sur `walker`. Sur ce dernier, plus fluide, celles qui arrivent roulent plus vite (112 km/h contre 88).
- **La récompense de vitesse n'a pas eu d'effet mesurable.** Entre trois intensités testées (un essai de 100 époques chacune, avant l'ajout du réseau cible), la vitesse moyenne est restée autour de 80 km/h.
- **Un seul modèle est évalué ici.** Les résultats varient d'un entraînement à l'autre, et l'apport de chaque ingrédient n'a pas été mesuré séparément.

**Pistes :** Double DQN pour corriger la surestimation de $Q$, entraînement mêlant `maze` et `walker`, ou un algorithme à actions continues pour un pilotage plus fin.

---

## 8. Architecture du code

**Le principe :** le jeu ne sait rien de l'IA. `game/` se joue au clavier tout seul, `RL/` vient s'y brancher. On peut donc changer l'algorithme sans toucher à la physique, et inversement.

```mermaid
flowchart LR
    subgraph game["game/ : le monde"]
        C["circuit.py<br>génère les pistes"] --> E["run.py<br>Engine : B parties en parallèle"]
        V["car.py<br>physique"] --> E
    end
    subgraph RL["RL/ : l'apprentissage"]
        R["rays.py<br>état"] --> M["MLP.py<br>Q(s, a)"]
        M --> T["replayBufferDQN.py<br>boucle d'entraînement"]
        L["dqn.py<br>loss"] --> T
    end
    E -->|"voitures, pistes"| R
    T -->|"accélérateur, volant"| E
    T -->|"poids et réglages"| A["agent.py<br>recharge un modèle"]
    A --> H["human_run.py<br>jouer contre l'IA"]
    E --> H
```

```text
├── main.py                  point d'entrée : interface, ou console avec --console
├── interface.py             formulaire de réglages, suivi de l'entraînement en direct
├── game/
│   ├── config.py            réglages du circuit, de la voiture et du jeu
│   ├── run.py               moteur par lots, caméra, GIF
│   ├── human_run.py         jeu au clavier et duel contre l'IA
│   └── objects/             circuit, voiture, compteur de vitesse
├── RL/
│   ├── config.py            tous les réglages d'entraînement
│   ├── agent.py             construit ou recharge un modèle
│   ├── models/MLP.py        le réseau
│   └── functions/           observations, loss, boucle d'entraînement
├── utils/                   journal et courbes
└── checkpoints/ gifs/ plots/   ce que produit un entraînement
```

Trois choix reviennent partout :

- **Tout est calculé par lots.** Génération, physique, rayons et réseau traitent toutes les parties d'un coup, sans boucle Python sur les voitures. C'est ce qui rend l'entraînement possible en quelques minutes sans carte graphique.
- **Tout est réglable.** Les réglages vivent dans deux fichiers `config.py`, et l'interface crée un champ pour chacun.
- **Un modèle voyage avec ses réglages.** Chaque nouveau fichier de poids contient aussi les rayons, les actions et le réseau utilisés. On peut donc tout changer et continuer à affronter ses anciens modèles.

## Références

- Mnih et al., [*Playing Atari with Deep Reinforcement Learning*](https://arxiv.org/abs/1312.5602), 2013 : le DQN et le replay buffer.
- Mnih et al., [*Human-level control through deep reinforcement learning*](https://www.nature.com/articles/nature14236), 2015 : le réseau cible.
- D. B. Wilson, *Generating random spanning trees more quickly than the cover time*, 1996 : l'algorithme derrière `maze`.
