# v0.16 native SAT-only check, NOT a model count.
# Reproduction of the measured Linux libz3 run; output path made relative.
import ctypes as C,time,json,hashlib
from pathlib import Path
codes={2:'AAAoAIAwAQA4AYBAAgBIACAqAKAyASA6AaBCAiBKAEAsAMA0AUA8AcBEAkBMAGAuAOA2AWA-AeBGAmBOBbBQBdBSBfBUBhBWBjBYBlBQBnBSBpBUBrBWBtBYBvBQBxBSBzBUB1BWB3BYB5BQB7BSB9BUB_BWCBBYCNBQCPBSCRBUCTBWCVBYCXBQCZBSCbBUCdBWCfBYChBQCjBSClBUCnBWCpBYC_BQDBBSDDBUDFBWDHBYDJBQDLBSDNBUDPBWDRBYDxBQDzBSD1BUD3BWD5BYBbAABdAIBfAQBhAYBjAgBbACBdAKBfASBhAaBjAiBbAEBdAMBfAUBhAcBjAkBbAGBdAOBfAWBhAeBjAmBlAABnAIBpAQBrAYBtAgBlACBnAKBpASBrAaBtAiBlAEBnAMBpAUBrAcBtAkBlAuBnA2BpA-BrBGBtBOBvAABxAIBzAQB1AYB3AgBvACBxAKBzASB1AaB3AiBvAsBxA0BzA8B1BEB3BMBvAGBxAOBzAWB1AeB3AmB5AAB7AIB9AQB_AYCBAgB5ACB7AKB9ASB_AaCBAiB5AsB7A0B9A8B_BECBBMB5AuB7A2B9A-B_BGCBBOCNAACPAICRAQCTAYCVAgCNAqCPAyCRA6CTBCCVBKCNAECPAMCRAUCTAcCVAkCNAuCPA2CRA-CTBGCVBOCXAACZAICbAQCdAYCfAgCXAqCZAyCbA6CdBCCfBKCXAsCZA0CbA8CdBECfBMCXAGCZAOCbAWCdAeCfAmChAACjAIClAQCnAYCpAgChAqCjAyClA6CnBCCpBKChAsCjA0ClA8CnBECpBMChAuCjA2ClA-CnBGCpBOC_AoDBAwDDA4DFBADHBIC_ACDBAKDDASDFAaDHAiC_AsDBA0DDA8DFBEDHBMC_AGDBAODDAWDFAeDHAmDJAoDLAwDNA4DPBADRBIDJACDLAKDNASDPAaDRAiDJAsDLA0DNA8DPBEDRBMDJAuDLA2DNA-DPBGDRBODxAoDzAwD1A4D3BAD5BIDxAqDzAyD1A6D3BCD5BKDxAsDzA0D1A8D3BED5BMDxAuDzA2D1A-D3BGD5BO',5:'BRABArAFAHBTAJAzANAPBVARA7AVAXBXAZBDAdAfBZAhBLAlAnBRApADAFAHBTAxALANAPBVA5ATAVAXBXBBAbAdAfBZBJAjAlAnBRApADAFAvBTAxALANA3BVA5ATAVA_BXBBAbAdBHBZBJAjAlBPBRApArAFAHBTAxAzANAPBVA5A7AVAXBXBBBDAdAfBZBJBLAlAnBRApArAFAvBTAxAzANA3BVA5A7AVA_BXBBBDAdBHBZBJBLAlBPBRApArAtAHBTAxAzA1APBVA5A7A9AXBXBBBDBFAfBZBJBLBNAnBaBcBeBgBiBkBmBoBqBsBuBwByB0B2B4B6B8B-CACMCOCQCSCUCWCYCaCcCeCgCiCkCmCoC-DADCDEDGDIDKDMDODQDwDyD0D2D4'}
h=2166136261
for s in codes.values():
 for b in s.encode():h=((h^b)*16777619)&0xffffffff
assert h==0x45e09a9c,(hex(h),{k:len(v) for k,v in codes.items()})
chars='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_'; clauses=[]
for k,s in codes.items():
 lits=[chars.index(s[i])*64+chars.index(s[i+1]) for i in range(0,len(s),2)]
 assert len(lits)%k==0
 for i in range(0,len(lits),k):clauses.append([-(v//2+1) if v%2 else v//2+1 for v in lits[i:i+k]])
assert len(clauses)==310
z=C.CDLL('libz3.so.4')
def bind(n,r,args):
 f=getattr(z,n);f.restype=r;f.argtypes=args;return f
ptr=C.c_void_p
mk=bind('Z3_mk_config',ptr,[]); ctx=bind('Z3_mk_context',ptr,[ptr]); free=bind('Z3_del_config',None,[ptr]); end=bind('Z3_del_context',None,[ptr]); ev=bind('Z3_eval_smtlib2_string',C.c_char_p,[ptr,C.c_char_p]); ver=bind('Z3_get_full_version',C.c_char_p,[])
def sat(block=None):
 text='(set-option :timeout 5000)\n'+''.join(f'(declare-const v{i} Bool)\n' for i in range(1,126))
 for c in clauses+([] if block is None else [block]):text+='(assert (or '+' '.join(f'v{x}' if x>0 else f'(not v{-x})' for x in c)+'))\n'
 text+='(check-sat)\n'; t=time.perf_counter(); cfg=mk();c=ctx(cfg);free(cfg);out=ev(c,text.encode()).decode().strip();end(c);return out,time.perf_counter()-t
r={'source_blob':'62026bbab4343abb99c1b17474508f2f3aafba58','fingerprint':hex(h),'variables':125,'clauses':310,'z3':ver().decode(),'trials':[sat() for i in range(3)]};print(json.dumps(r,indent=2));Path('comp_check.json').write_text(json.dumps(r,indent=2))
