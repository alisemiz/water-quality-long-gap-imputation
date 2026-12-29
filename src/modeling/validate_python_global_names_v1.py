"""Dependency-free check of unresolved global references in Python scopes.

This is deliberately a name-binding check, not proof that Torch numerics ran.
It examines nested scopes with Python's own symbol table and never imports
the checked source or executes attached data.
"""
import builtins
import symtable
from pathlib import Path

IMPLICIT_GLOBALS={'__name__','__file__','__package__','__doc__','__builtins__',
                  '__spec__','__loader__','__cached__','__annotations__'}

def undefined_global_references(source,filename='<source>'):
    tree=symtable.symtable(source,str(filename),'exec')
    available={s.get_name() for s in tree.get_symbols()
               if s.is_assigned() or s.is_imported() or s.is_namespace()}
    available.update(dir(builtins));available.update(IMPLICIT_GLOBALS)
    def scan(scope):
        missing=[{'scope':scope.get_name(),'scope_line':scope.get_lineno(),'name':s.get_name()}
                 for s in scope.get_symbols()
                 if s.is_global() and s.is_referenced() and s.get_name() not in available]
        for child in scope.get_children():missing.extend(scan(child))
        return missing
    return scan(tree)

def validate_file(path):
    path=Path(path)
    missing=undefined_global_references(path.read_text(encoding='utf-8'),path)
    if missing:raise ValueError('Unresolved Python global references: '+str(path)+' '+str(missing))
    return {'path':str(path),'unresolved_global_count':0}
