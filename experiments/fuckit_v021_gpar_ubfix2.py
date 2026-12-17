"""Second GPAR UB repair, after UBSan isolated GraphNode::getMaxDouble."""
from pathlib import Path
import re,sys
root=Path(sys.argv[1])/"ARC-Planner/src"
p=root/"graphnode.h";s=p.read_text()
for method,field in [("getMaxDouble","max_size_double"),("getMinDouble","min_size_double"),("getMostDouble","most_color_double")]:
 pattern=r"bool "+method+r"\(\)\{\s*"+field+r"=true;\s*\}"
 s,n=re.subn(pattern,"bool "+method+"() const{\n        return "+field+";\n    }",s)
 assert n==1,method
p.write_text(s)
# Unknown predicate must fail closed instead of returning undefined bool.
p=root/"expression.h";s=p.read_text()
a=s.index("    virtual bool check(StateDescriptor *sd, State *s){")
b=s.index("    int add_new_node_simple",a)
x=s[a:b];i=x.rfind("    }")
assert i>0 and "return graphNode->check_horizontal_middle_node();" in x
x=x[:i]+'        throw std::logic_error("Unsupported predicate in Expression::check");\n'+x[i:]
p.write_text(s[:a]+x+s[b:])
print("GPAR graph copy getters and unsupported predicate fallthrough fixed")
