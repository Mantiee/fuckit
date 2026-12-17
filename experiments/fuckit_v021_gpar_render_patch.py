"""Instrument GPAR validator to emit actual pixel state; prohibit target-copy action."""
from pathlib import Path
import sys
root=Path(sys.argv[1])/"ARC-Planner/src"
p=root/"validator.cpp";s=p.read_text()
old="if( vps[ l ] )\n\t\t\t\tdelete vps[ l ];"
assert s.count(old)==1
s=s.replace(old,'''if( vps[l] ){
                auto graph=vps[l]->getState()->getGraph();
                auto sd=dom->getStateDescriptor();
                for(auto kv: graph->getPixelColor()){
                    auto px=graph->getPixel(kv.first);
                    cout << "V021_PIXEL " << l << " " << px->getX() << " " << px->getY() << " " << sd->getObjectName(kv.second) << endl;
                }
                delete vps[l];
            }''')
(root/"render.cpp").write_text(s)
p=root/"expression.h";s=p.read_text()
old="    virtual int insert_output_node(StateDescriptor *sd, State *s, int number){"
assert s.count(old)==1
p.write_text(s.replace(old,old+'\n        throw std::logic_error("Goal-dependent output insertion is disabled");'))
print("Input-only renderer generated; goal-dependent action disabled")
