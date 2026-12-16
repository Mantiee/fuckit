"""Minimal UB fixes for pinned GPAR; no search or semantic changes."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/"ARC-Planner/src/state_descriptor.h"
s=p.read_text()
a="            _type_id_to_object_id[it->second].push_back(next_object_id);\n        }\n\n    }"
b="        }\n\n    }\n\n\tvector< int > getTypedPointerIDs"
assert s.count(a)==1 and s.count(b)==1, "unexpected upstream source"
s=s.replace(a,a.replace("\n\n    }","\n        return true;\n    }"))
s=s.replace(b,b.replace("\n\n    }","\n        return true;\n    }"))
p.write_text(s)
print("GPAR bool fallthrough fixes applied")
