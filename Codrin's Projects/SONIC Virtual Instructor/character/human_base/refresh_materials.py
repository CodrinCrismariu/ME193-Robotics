"""Apply the approved painted material revision to an already animated native scene."""
from pathlib import Path
import sys
import bpy

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from character.human_base.materials import apply
from character.human_base.studio import save

if __name__=="__main__":
    apply()
    path=Path(sys.argv[sys.argv.index("--")+1]).resolve()
    save(path)

