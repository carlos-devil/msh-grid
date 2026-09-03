from dataclasses import dataclass, field
from typing import List, Dict, Tuple

@dataclass
class cNode:

    nID: int = 0
    dexr: float = 0
    deyr: float = 0
    dezr: float = 0
    
    dexi: float = 0
    deyi: float = 0
    dezi: float = 0

@dataclass
class Node:

    nID: int = 0
    x: float = 0 
    y: float = 0
    z: float = 0
    dexx: float = 0
    deyy: float = 0
    dezz: float = 0

@dataclass
class NodeSet:
    name: str = ""
    nodes: List[Node] = field(default_factory=list)
    dnall: Dict = field(default_factory=dict)

    def add_node(self, node: Node):
        self.nodes.append(node)
        self.dnall[node.nID] = node  
    
    def get_node(self, nid: int) -> Node:
        """Cerca e restituisce un nodo in base al suo nID."""
        if nid in self.dnall:
            return self.dnall[nid]
        raise ValueError(f"Nodo {nid} non trovato.")

    @property
    def numNd(self) -> int:
        """Restituisce dinamicamente il numero di nodi correnti."""
        return len(self.nodes)
    
    @property
    def nodes_id(self) -> List[int]:
        """Lista degli ID dei nodi appartenenti al NodeSet"""
        return [node.nID for node in self.nodes]

@dataclass
class ModeSet:
    name: str = ""
    eig : int = 0
    nd  : int = 0
    freq: float = 0.0
    nodes: List[cNode] = field(default_factory=list)
    dnall: Dict = field(default_factory=dict)

    def add_node(self, node: cNode):
        self.nodes.append(node)
        self.dnall[node.nID] = node  
    
    def upd_node(self, nid: int, dexi: float, deyi: float, dezi: float):
        """Aggiorna le componenti immaginarie di un nodo esistente."""
        if nid not in self.dnall:
            raise ValueError(f"Nodo {nid} non trovato.")

        node = self.dnall[nid]

        node.dexi = dexi
        node.deyi = deyi
        node.dezi = dezi

    def get_node(self, nid: int) -> cNode:
        """Cerca e restituisce un nodo in base al suo nID."""
        if nid in self.dnall:
            return self.dnall[nid]
        raise ValueError(f"Nodo {nid} non trovato.")

    @property
    def numNd(self) -> int:
        """Restituisce dinamicamente il numero di nodi correnti."""
        return len(self.nodes)
    
    @property
    def nodes_id(self) -> List[int]:
        """Lista degli ID dei nodi appartenenti al NodeSet"""
        return [node.nID for node in self.nodes]

# --- MAGIC METHODS ---
    
    # to be implemented
    # -----------------
    # Converting an object into an iterator
    # def __iter__(self):
    #     return iter(self.nodes)

    # def __getitem__(self, index):
    #     """Permette l'indicizzazione e lo slicing (es. nodeset[0] o nodeset[1:3])."""
    #     return self.nodes[index]

    # def __len__(self) -> int:
    #     """Permette di usare len(nodeset) standard di Python."""
    #     return len(self.nodes)

@dataclass
class Element:

    eID: int = 0
    econn : List[int] = field(default_factory=list)

    def get_node_coords_byID(self, nid: int, node_set: NodeSet) -> Tuple[float, float, float]:
        """
        Return node coords from passed nodeID
        """
        if nid not in self.econn:
            raise ValueError(f"Node {nid} does not belong to this element (eID: {self.eID}).")

        node = node_set.get_node(nid)
        return (node.x, node.y, node.z)

    def centroid(self, node_set: NodeSet) -> Tuple[float, float, float]:
        """
        Compute the element centroid by averaging the coordinates of its
        nodes, looked up from the given NodeSet.
        """
        if not self.econn:
            return (0.0, 0.0, 0.0)

        sum_x = sum_y = sum_z = 0.0
        num_nodes = len(self.econn)

        for nid in self.econn:
            node = node_set.get_node(nid)
            sum_x += node.x
            sum_y += node.y
            sum_z += node.z

        return (sum_x / num_nodes, sum_y / num_nodes, sum_z / num_nodes)

@dataclass
class ElementSet:
    name:  str = ""
    etype: str = ""
    nconn: int = 0
    elements: List[Element] = field(default_factory=list)
    deall: Dict = field(default_factory=dict)

    def add_element(self, element: Element):
        self.elements.append(element)
        self.deall[element.eID] = element  

    def __add__(self, other: "ElementSet") -> "ElementSet":
        """
        Overload del '+' per unire due ElementSet (es. set3 = set1 + set2).
        Rimuove automaticamente gli elementi duplicati basandosi sull'eID.
        """
        # 1. Crea il nome combinato
        # new_name = f"{self.name}_{other.name}"
        
        # 2. Gestisci il tipo di elemento nel caso in cui i set siano diversi
        # Se unisci Hex8 e Tet4, il nuovo set sarà di tipo "Mixed"
        new_etype = self.etype if self.etype == other.etype else "Mixed"
        new_nconn = self.nconn if self.nconn == other.nconn else 0
        
        # 3. Usa un dizionario per filtrare i duplicati. 
        # Le chiavi sono gli eID, i valori sono gli oggetti Element.
        merged_dict = {el.eID: el for el in self.elements}
        
        for el in other.elements:
            if el.eID not in merged_dict:
                merged_dict[el.eID] = el
                
        # 4. Restituisci un nuovo ElementSet con la lista dei valori del dizionario
        return ElementSet(
            # name=new_name,
            etype=new_etype,
            nconn=new_nconn,
            elements=list(merged_dict.values())
        )

    @property
    def numEl(self) -> int:
        """Restituisce dinamicamente il numero di nodi correnti."""
        return len(self.elements)
    
@dataclass
class Face:

    eID: int = 0
    fID: int = 0
    fconn: List[int] = field(default_factory=list)

@dataclass
class SurfaceSet:
    name:  str = ""
    faces: List[Face] = field(default_factory=list)
    etype: str = ""

    def add_face(self, face: Face):
        self.faces.append(face)

@dataclass
class LoadStep:
    """
    Data associated with one CalculiX load step.

    Attributes
    ----------
    modes : Dict[tuple[int, int], List[ModeSet]]
        Modes indexed by (nodal_diameter, eigenvalue).
    """

    start: int
    end: int
    static: bool = False
    frequency: bool = False
    nfreq    : int = 0
    ndmin    : int = -1
    ndmax    : int = -1
    node_file: bool = False
    el_file: bool = False
    node_print: bool = False
    nset: NodeSet = field(default_factory=lambda: NodeSet())
    
    # Modes indexed by (nodal_diameter, eigenvalue)
    modes: Dict[Tuple[int, int], ModeSet] = field(default_factory=dict)