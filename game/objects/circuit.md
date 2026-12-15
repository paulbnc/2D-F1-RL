# Génération de circuits : les maths

Un circuit est un tenseur `track` de forme `(B, H, L)` : `1` = hors piste, `0` = route.
Les $B$ circuits sont générés en parallèle. Départ et arrivée sont toujours sur un bord,
et la route ne se touche jamais : un seul trajet possible.

Deux profils, choisis par `generate(batch_size, profile)` :

| Profil | Principe | Échec possible | Aspect |
|---|---|---|---|
| `"walker"` | marcheur à cap continu qui s'évite lui-même | oui, rejet et relance | virages variés, courbes libres |
| `"maze"` | chemin unique dans un labyrinthe aléatoire sur une grille | seulement si trop court, rejet et relance | virages à 90° arrondis |

Notations communes :

- $w$ = `half_width` : demi-largeur de la route ;
- $c$ = `clearance` : herbe minimale entre deux tronçons ;
- $\delta$ = `step` : longueur d'un pas ;
- un point est $p = (x, y)$ avec $x \in [0, L-1]$ et $y \in [0, H-1]$.

## 1. Condition commune : pas de contact

Deux tronçons de demi-largeur $w$ sont séparés d'au moins $c$ pixels d'herbe si leurs axes sont à une distance
supérieure à

$$
R = 2w + c \qquad (\texttt{reach})
$$

Les deux profils garantissent cette condition, chacun à sa façon.

## 2. Dessin de la route (commun)

On part d'un tenseur rempli de $1$. Pour chaque point $p_i$ du tracé, on pose un disque de rayon $w$ à $0$ :

$$
\text{track}(u) = 0 \iff \exists i,\ \lVert u - p_i \rVert \le w
$$

Tout se fait en un seul `scatter_` sur $B \times T \times D$ indices ($T$ points, $D$ pixels par disque).
Les indices hors image vont dans une case poubelle, ce qui permet à la route de sortir proprement par un bord.
Avec $\delta \le w$, les disques se chevauchent et forment une bande continue.

---

## Profil `walker`

### 3. Courbure : chaîne de Markov AR(1)

La courbure normalisée $\kappa_t$ ($\pm 1$ = virage le plus serré possible) suit un processus autorégressif
d'ordre 1, version discrète d'un processus d'Ornstein-Uhlenbeck :

$$
\kappa_{t+1} = \rho\,\kappa_t + \sqrt{1-\rho^2}\;\sigma\,\varepsilon_t,
\qquad \varepsilon_t \sim \mathcal{N}(0, 1)
$$

- $\rho$ = `curvature_persistence` $\in [0, 1)$ : mémoire de la chaîne. La corrélation après $n$ pas vaut $\rho^n$,
  donc un virage dure typiquement $1 / (1-\rho)$ pas. $\rho$ proche de $1$ donne de longues courbes cohérentes.
- $\sigma$ = `curvature_std` : écart-type stationnaire de $\kappa$. Le facteur $\sqrt{1-\rho^2}$ le rend
  indépendant de $\rho$, car $\operatorname{Var}(\kappa) = \rho^2 \operatorname{Var}(\kappa) + (1-\rho^2)\sigma^2$
  a pour point fixe $\sigma^2$.

### 4. Cap, position et rayon minimal

Avec $r$ = `min_radius`, le virage maximal par pas est

$$
\Delta\theta_{\max} = \frac{\delta}{r}
$$

Le virage voulu est

$$
\Delta\theta^{\star}_t = \operatorname{clamp}\!\left(\kappa_t\,\Delta\theta_{\max} + a_t,\; -\Delta\theta_{\max},\; \Delta\theta_{\max}\right)
$$

où $a_t$ est l'attraction vers la sortie (section 7). Le virage réellement pris $\Delta\theta_t$ est le candidat
autorisé le plus proche de $\Delta\theta^{\star}_t$ (section 6). Puis

$$
\theta_{t+1} = \theta_t + \Delta\theta_t,
\qquad
p_{t+1} = p_t + \delta\,(\cos\theta_{t+1},\ \sin\theta_{t+1})
$$

Le rayon de courbure local vaut donc toujours au moins $r$.

### 5. Évitement de soi : lag et carte des tampons

**Voisins légitimes.** Les points récents sont forcément proches du point courant : il faut les ignorer.
Sur un arc de rayon $r$, deux points séparés de $n$ pas sont à la distance (corde)

$$
d(n) = 2r \sin\!\left(\frac{n\,\delta}{2r}\right)
$$

qui croît jusqu'au demi-tour. On prend le plus petit $n$ tel que $d(n) > R + \delta$ :

$$
\text{lag} = \left\lceil \frac{2r}{\delta} \arcsin\!\left(\frac{R + \delta}{2r}\right) \right\rceil + 1
$$

Au-delà de lag pas, un point qui revient à moins de $R$ est un vrai retour du tracé sur lui-même.
L'arcsinus n'existe que si

$$
2r > R + \delta
$$

c'est-à-dire qu'**une épingle doit être plus large que la route plus la marge**. Le constructeur le vérifie.

**Carte des tampons.** Pour tester la condition en $O(1)$, on garde pour chaque pixel $u$

$$
S(u) = \min \left\lbrace i \;:\; \lVert p_i - u \rVert \le R \right\rbrace
$$

À chaque pas $t$, on pose un disque de rayon $R$ autour de $p_t$ avec `scatter_reduce(amin)`.
Un point futur $q_{t+j}$ est en collision si et seulement si

$$
S(q_{t+j}) < t + j - \text{lag}
$$

Le minimum (et non la dernière valeur écrite) est essentiel : un passage récent ne doit pas masquer un passage ancien.

### 6. Anticipation : choix du virage

Ne regarder qu'un pas devant ne suffit pas : avec un rayon de braquage fini, le marcheur finirait face à un mur.
On teste donc $K$ = `n_candidates` virages constants $\Delta\theta_k \in [-\Delta\theta_{\max}, \Delta\theta_{\max}]$,
chacun sur $M$ = `lookahead` pas :

$$
q_{k,j} = p_t + \delta \sum_{m=1}^{j} \bigl(\cos(\theta_t + m\,\Delta\theta_k),\ \sin(\theta_t + m\,\Delta\theta_k)\bigr),
\qquad j = 1, \dots, M
$$

Un candidat est libre si tous ses points respectent la section 5 et les règles de bord (section 7).
On choisit

$$
k^{\star} = \arg\min_{k \text{ libre}} \bigl\lvert \Delta\theta_k - \Delta\theta^{\star}_t \bigr\rvert
$$

Si aucun candidat n'est libre, le marcheur est bloqué et le circuit est abandonné.
Il faut $M\delta \le \pi r$ (au plus un demi-tour) pour que l'anticipation ne boucle pas sur elle-même.

### 7. Départ, bords et sortie

- **Départ** : un bord tiré uniformément parmi 4, une position uniforme le long du bord en restant à $R$ des coins,
  et un cap perpendiculaire vers l'intérieur. Les $\lceil (w + c)/\delta \rceil + 1$ premiers pas sont une ligne droite
  forcée pour quitter le bord.
- **Bande interdite** : tant que $t + j <$ `exit_after`, tout point à moins de $w + c$ d'un bord est interdit.
- **Attraction** : à partir de `exit_after`, avec $g$ = `exit_gain` et $\theta_n$ l'angle de la normale sortante
  du bord le plus proche,

$$
a_t = g \cdot \operatorname{wrap}(\theta_n - \theta_t),
\qquad
\operatorname{wrap}(\alpha) = \operatorname{atan2}(\sin\alpha, \cos\alpha) \in [-\pi, \pi]
$$

- **Sortie franche** : la bande devient franchissable, mais seulement si $\cos(\theta - \theta_n) \ge \cos(\alpha_{\max})$
  avec $\alpha_{\max}$ = `exit_max_angle`. La route sort donc du tenseur au lieu de longer le mur.
- **Arrivée** : le premier point hors de l'image, ramené sur le bord.

### 8. Rejet

`generate` relance des lots de $B$ marcheurs et garde ceux qui sont sortis, dans la limite de `max_attempts` lots.
C'est un échantillonnage par rejet : la loi obtenue est celle des marches réussies.
Plus `exit_after` est grand, plus le circuit est long et plus le taux de réussite baisse.

---

## Profil `maze`

### 9. Le graphe

On pose une grille de sommets espacés de $s$ = `cell_size`, centrée dans l'image et à au moins $w + c$ des bords :

$$
n_x = \left\lfloor \frac{L - 1 - 2(w + c)}{s} \right\rfloor + 1,
\qquad
n_y = \left\lfloor \frac{H - 1 - 2(w + c)}{s} \right\rfloor + 1
$$

Le sommet $(i, j)$ est au pixel $o + s\,(i, j)$, où $o$ centre la grille. Chaque sommet est relié à ses
voisins haut, bas, gauche et droite : c'est le graphe grille $G$ à $N = n_x n_y$ sommets.

### 10. Arbre couvrant uniforme et marche à boucles effacées

Un **arbre couvrant** de $G$ relie tous les sommets sans cycle : c'est un labyrinthe parfait.
Entre deux sommets $u$ et $v$, il existe **un et un seul** chemin dans l'arbre. C'est exactement la propriété
« un seul trajet possible ».

L'**algorithme de Wilson** tire un arbre couvrant uniformément parmi tous les arbres couvrants de $G$.
Une conséquence directe : le chemin de $u$ à $v$ dans cet arbre a la même loi que la **marche aléatoire
à boucles effacées** (LERW) de $u$ jusqu'à $v$. Il n'est donc pas nécessaire de construire tout l'arbre.

1. On lance une marche aléatoire simple $X_0 = u, X_1, X_2, \dots$ jusqu'à atteindre $v$ ;
   à chaque pas, $X_{n+1}$ est un voisin uniforme de $X_n$ (une chaîne de Markov sur $G$).
2. On efface les boucles dans l'ordre chronologique. En pratique, on mémorise pour chaque sommet $x$
   sa **dernière sortie** $\text{next}(x) = X_{n+1}$, où $n$ est le dernier passage en $x$.
3. Le chemin effacé se lit en suivant les pointeurs : $u,\ \text{next}(u),\ \text{next}(\text{next}(u)), \dots, v$.

Pourquoi ça marche : après la dernière visite d'un sommet, la marche ne revient jamais sur ce sommet.
Les pointeurs de dernière sortie ne peuvent donc pas former de cycle, et ils mènent tous à $v$.

La marche atteint $v$ presque sûrement (graphe fini et connexe), en $O(N \log N)$ pas en moyenne sur une grille.
Tout est batché : $B$ marches avancent en même temps, chacune s'arrête en atteignant sa cible.

### 11. Départ, arrivée et sorties

- $u$ et $v$ sont tirés uniformément sur les côtés de la grille, avec $u \ne v$.
  À chacun est associé son côté, donc une direction sortante $e \in \lbrace (0,-1), (0,1), (-1,0), (1,0) \rbrace$.
- La polyligne de contrôle (en coordonnées de grille) est

$$
u + 2e_u,\ \ u + e_u,\ \ u = x_0,\ x_1,\ \dots,\ x_m = v,\ \ v + e_v,\ \ v + 2e_v
$$

- Les points virtuels $u + 2e_u$ et $v + 2e_v$ tombent hors de l'image, donc la route traverse bien le bord.
- Départ et arrivée renvoyés : la projection de $u$ et $v$ sur leur bord. Cap de départ : $-e_u$.

### 12. Lissage

Tous les segments de la polyligne mesurent $s$. On les échantillonne en $k = \lceil s/\delta \rceil$ points
chacun, puis on applique une **moyenne glissante** de largeur $k$ (donc de longueur $s$) :

$$
\tilde p_i = \frac{1}{k} \sum_{m=0}^{k-1} p_{i - \lfloor k/2 \rfloor + m}
$$

Une moyenne glissante de longueur $s$ sur une polyligne à pas $s$ donne la **B-spline quadratique** des sommets
(limite de l'algorithme de Chaikin) : les lignes droites restent droites, et chaque coin est remplacé par
un arc de parabole entre les milieux des deux segments.

**Rayon d'un virage à 90°.** L'arc est la courbe de Bézier quadratique de points de contrôle
$P_0 = (0, -h)$, $P_1 = (0, 0)$, $P_2 = (h, 0)$ avec $h = s/2$. Son rayon minimal, au milieu, vaut

$$
r_{\text{coin}} = \frac{\lVert B'(\tfrac12) \rVert^3}{\lvert B'(\tfrac12) \times B''(\tfrac12) \rvert}
= \frac{(h\sqrt2)^3}{4h^2} = \frac{h}{\sqrt2} = \frac{s}{2\sqrt2} \approx 0.35\,s
$$

Pour que le bord intérieur du virage ne se replie pas, il faut $r_{\text{coin}} \ge w$, soit

$$
s \ge 2\sqrt2\,w \approx 2.83\,w
$$

### 13. Pas de contact

Deux sommets distincts du chemin sont à au moins $s$ l'un de l'autre, et deux tronçons parallèles non consécutifs
sont exactement à $s$. Le lissage ne rapproche pas deux tronçons non consécutifs : un coin est coupé vers
l'intérieur, et le sommet diagonal intérieur ne peut pas être sur le chemin sans créer un cycle.
Il suffit donc de

$$
s \ge R = 2w + c
$$

que le constructeur vérifie. Contrôle numérique sur 64 circuits ($w = 8$, $c = 4$, $s = 28$) : la distance
minimale entre points séparés de plus de $2s$ le long du tracé vaut $28 = s$.

---

## Paramètres

| Paramètre | Symbole | Profil | Rôle |
|---|---|---|---|
| `H`, `L` | $H, L$ | les deux | taille du tenseur |
| `half_width` | $w$ | les deux | demi-largeur de la route |
| `clearance` | $c$ | les deux | herbe minimale entre deux tronçons |
| `step` | $\delta$ | les deux | pas d'échantillonnage du tracé, au plus $w$ |
| `min_radius` | $r$ | walker | rayon de braquage minimal, $2r > 2w + c + \delta$ |
| `curvature_persistence` | $\rho$ | walker | durée des virages |
| `curvature_std` | $\sigma$ | walker | intensité des virages |
| `n_candidates` | $K$ | walker | finesse du choix de virage |
| `lookahead` | $M$ | walker | anticipation en pas, $M\delta \le \pi r$ |
| `exit_after` | | walker | pas avant de pouvoir sortir, règle la longueur |
| `exit_gain` | $g$ | walker | force de l'attraction vers le bord |
| `exit_max_angle` | $\alpha_{\max}$ | walker | angle maximal entre cap et normale en sortie |
| `max_steps` | | walker | pas maximum par marcheur |
| `max_attempts` | | les deux | lots maximum dans `generate` |
| `cell_size` | $s$ | maze | pas de la grille, $s \ge 2w + c$ et idéalement $s \ge 2.83\,w$ |
| `min_cells` | | maze | nombre minimal de sommets du chemin, les chemins plus courts sont rejetés |
| `dtype`, `device`, `generator` | | les deux | type du tenseur, CPU ou GPU, reproductibilité |

## Limites connues

- **walker** : le taux de réussite baisse avec la longueur. Sur une image de 256 par 256 avec $w = 5$, $c = 4$,
  $r = 12$, environ 28 % des marcheurs sortent pour `exit_after` = 600, 8 % pour 1000 et 2 % pour 1500.
  Le marcheur glisse aussi souvent le long de la bande interdite, ce qui donne des lignes droites parallèles aux bords.
- **maze** : la longueur du chemin est très variable. Les chemins de moins de `min_cells` sommets sont rejetés,
  ce qui fait baisser le taux de réussite quand `min_cells` approche du nombre total de sommets $N$.
  Les virages ont tous le même rayon $\approx 0.35\,s$ et les droites ont des longueurs multiples de $s$.
