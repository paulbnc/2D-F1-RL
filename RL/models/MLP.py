from torch import nn



class MLP(nn.Module):

    def __init__(self,
                 dim_in:int,
                 dim_out:int,
                 nb_layers:int=None,
                 layers_size:list=None,
                 activation=nn.ReLU
                 ):

        '''On construit un MLP : on prend en entrée une dimension des données, une dimension de sortie (nombre d'actions)
        un nombre de couches, une liste de tuples pour les sizes des couches (la liste est prioritaire)
        si pas de liste en entrée, on a nb_layers couches
        
        Si aucune des deux : on divise par deux la taille de l'entrée à chaque couche jusqu'à la sortie.

        activation ReLU par défaut.
        '''

        super().__init__()

        couches=[]
        
        if layers_size is not None:
            if layers_size[-1][1]!=dim_out or layers_size[0][0]!=dim_in:
                raise IndexError
            cpt=0
            for d1,d2 in layers_size:
                couches.append(nn.Linear(d1,d2))
                cpt+=1
                if cpt!=len(layers_size):
                    couches.append(activation())

        elif nb_layers is not None:

            sizes = [round(dim_in*(dim_out/dim_in)**(i/nb_layers)) for i in range(nb_layers+1)]

            for d1,d2 in zip(sizes, sizes[1:]):
                couches.append(nn.Linear(d1,d2))
                couches.append(activation())
            couches.pop()

        else:

            start = dim_in
            end = start//2

            while (end>dim_out):
                couches.append(nn.Linear(start, end))
                couches.append(activation())
                start = end
                end = start//2

            couches.append(nn.Linear(start, dim_out))

        self.net = nn.Sequential(*couches)
        

    def forward(self, x):
        return self.net(x)