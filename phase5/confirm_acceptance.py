"""Validate real teacher/student first-divergence and acceptance on newly sealed confirmation parents."""

import argparse
import json
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest, save_json
from phase5.fit_student import TeacherBank, prepare_components
from phase5.reproject_context import open_sidecar
from phase5.students import Compact, Student
from phase5.teacher_capture import accepted
from phase4.horizon_report import median_ci


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student",required=True,type=Path)
    parser.add_argument("--shared",required=True,type=Path)
    parser.add_argument("--eagle",type=Path)
    parser.add_argument("--context-replay",type=Path)
    parser.add_argument("--groups",type=int,default=24)
    args=parser.parse_args()
    out=Path(os.environ["ROM_NEXT_RUN"])
    receipt=json.loads((args.shared/"teacher_capture.json").read_text())
    if file_digest(args.shared/"confirm-draft-teacher.pt")!=receipt["reports"]["confirm"]["sha256"]:
        raise ValueError("Unverified final target path archive")
    source=torch.load(args.student,map_location="cpu",mmap=True,weights_only=True)
    conf=Student(**source["config"])
    teacher_receipt = receipt["reports"]["confirm"]["sha256"]
    if conf.family=="eagle":
        if not args.eagle:
            raise ValueError("Evaluate recursive acceptance alongside its official teacher")
        seal=json.loads((args.eagle/"eagle_capture.json").read_text())
        teacher_receipt = seal["coverage"]["confirm"]["sha256"]
        if teacher_receipt!=file_digest(args.eagle/"confirm-eagle-teacher.pt"):
            raise ValueError("Unverified official teacher confirmation archive")
    method = source["recipe"].get("context_method")
    if bool(method) != bool(args.context_replay):
        raise ValueError("Use the same feature basis on independently replayed confirmation prefixes")
    contexts = open_sidecar(args.context_replay, method)
    if contexts is not None and source["context_basis_sha256"] != contexts[1]:
        raise ValueError("Confirmation feature coordinates differ from the trained model")
    bank=TeacherBank([args.shared],"confirm","cuda",eagle=[args.eagle] if args.eagle else (),contexts=contexts)
    _,embedding,markov,_=prepare_components(conf.family)
    draft=Compact(conf,source["state"]["ids"],embedding,markov).cuda()
    draft.load_state_dict(source["state"])
    draft.eval()
    pairs=[]
    for ids in torch.arange(len(bank.geometry),device="cuda").split(args.groups):
        known,pos,anchor,skip,labels,_,shifted_ids=bank.batch(ids,source["training_history"])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            branch=draft.propose(known,pos,anchor,labels["previous"][:,0].long(),shifted_ids)
        teacher=bank.proposal.index_select(0,ids)
        student_a=accepted(branch,labels["truth"],labels["valid"])
        teacher_a=accepted(teacher,labels["truth"],labels["valid"])
        parent=bank.parents.index_select(0,ids)
        request=bank.geometry.index_select(0,ids)[:,2]
        pairs.extend(torch.stack((parent,request,skip,student_a,teacher_a),dim=1).tolist())
    summaries={}
    for name,condition in (("all",lambda x:x>=0),("early_128",lambda x:x<128),
                           ("late_128",lambda x:x>=128),("late_512",lambda x:x>=512),
                           ("offset_512",lambda x:x==512),("offset_1024",lambda x:x==1024)):
        grouped={}
        requests=set()
        for parent,request,offset,a,b in pairs:
            if condition(offset):
                grouped.setdefault(parent,[]).append((a,b))
                requests.add(request)
        contrasts=[sum(a-b for a,b in rows)/len(rows) for rows in grouped.values()]
        actual=[pair for rows in grouped.values() for pair in rows]
        if actual:
            n=len(actual)
            student_a,teacher_a=(sum(x[i] for x in actual)/n for i in (0,1))
            summaries[name]=dict(prompts=len(requests),source_documents=len(grouped),anchors=n,
                                 student_A=student_a,teacher_A=teacher_a,
                                 retention=student_a/teacher_a if teacher_a else None,
                                 parentwise_median_difference=median_ci(contrasts),
                                 survival_student=[sum(a>=i for a,_ in actual)/n for i in range(1,8)],
                                 survival_teacher=[sum(b>=i for _,b in actual)/n for i in range(1,8)])
    save_json(out/"confirm_acceptance.json",dict(scopes=summaries,records=pairs,
              independent_unit="source document",parent_documents=bank.parent_documents,
              record_columns=["document_index","trajectory_start","offset","student_A","teacher_A"],
              model=source["config"],checkpoint_sha256=file_digest(args.student),
              training_step=source["step"],training_history=source["training_history"],
              teacher_trajectory_sha256=teacher_receipt,
              context_replay_sha256=file_digest(args.context_replay/"context_replay.json") if contexts else None,
              shared_trajectory_receipt=file_digest(args.shared/"teacher_capture.json")))
    print(summaries,flush=True)


if __name__=="__main__":
    main()
