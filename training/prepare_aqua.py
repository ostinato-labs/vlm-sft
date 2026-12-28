"""Convert AquaPlasticWaste v1 to Aqua Mini-compatible multimodal SFT examples.

Use --limit N for a small trial (in addition to all unchanged Mini examples).
For complete data, omit --limit. The ZIP is never extracted to disk.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "3")
import polars as pl
from PIL import Image, UnidentifiedImageError

MINI = Path(__file__).resolve().parents[1] / "data" / "aqua_mini"
CATS = ("bottle","cap","foam","polythene","shoe","wrapper")
FIELDS = ("category","visibility","vegetation","wrap_sign","exposed_edge","near_structure")
SPLITS = ("train","val","test")
INDEX = ("split","row","original","instance_id","bbox_xywh","crop_xywh",*FIELDS,"source","frame_group","query_box")
RAW = re.compile(r"dal_img_(\d+)\.jpe?g$",re.I)
ANN = re.compile(r"(?:^|/)instance_segmentation/multiclass/instance_json/dal_img_instance_(\d+)\.json$", re.I)
SCHEMA = {"image":pl.Struct({"bytes":pl.Binary,"path":pl.String}),"query":pl.String,"label":pl.List(pl.String)}
PROMPT = ("仅分析图中央目标，框坐标 {box} 为左上角和右下角，按 0–1000 归一化。"
          "仅判断框内指定目标的类别。只输出 JSON，且只包含 category 字段，"
          "取值为 bottle/cap/foam/polythene/shoe/wrapper。")


def compact(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def log(**data):
    print(compact(data),flush=True)


def save_text(path,text):
    tmp = path.with_name(path.name+".writing")
    tmp.write_text(text,encoding="utf8")
    tmp.replace(path)


def save_json(path,data):
    save_text(path,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def parse_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


class Archive:
    def __init__(self, path):
        self.zf = zipfile.ZipFile(path)
        self.mode = "complete"
        items = [dict(info=m,name=m.filename,crc=m.CRC,size=m.file_size) for m in self.zf.infolist() if not m.is_dir()]
        self.raw,self.ann = {},{}
        for r in items:
            n = r["name"].replace("\\","/")
            r["base"] = n.rsplit("/",1)[-1]
            a = ANN.search(n)
            b = RAW.fullmatch(r["base"])
            if a:
                target, frame = self.ann,int(a[1])
            elif b and ("raw images/" in n.lower() or "/" not in n):
                target, frame = self.raw,int(b[1])
            else:
                continue
            require(frame not in target, f"Duplicate source ID {frame}: {n}")
            target[frame] = r
        require(self.raw, "No raw dal_img_NNNN.jpg images found under Raw Images/.")
        require(self.ann, "No instance_segmentation/multiclass/instance_json/dal_img_instance_NNNN.json found. Wait for annotations or check paths.")

    def get(self, record):
        return self.zf.read(record["info"])

    def close(self):
        self.zf.close()


def mini_data(root):
    index = list(csv.DictReader((root/"_metadata/targets.csv").open(encoding="utf-8-sig",newline="")))
    byrow = {(r["split"],int(r["row"])):r for r in index}
    require(len(byrow)==len(index),"Duplicate Mini index row")
    frame_split, rows = {}, {}
    meta = pl.read_parquet_metadata(root/"train.parquet")
    # Keep both the Hugging Face Image feature and the serialized Arrow schema.
    meta = {k:meta[k] for k in ("huggingface","ARROW:schema")}
    features = json.loads(meta["huggingface"])["info"]["features"]
    require(features["image"]["_type"]=="Image", "Mini is missing its Hugging Face Image feature")
    for split in SPLITS:
        t = pl.read_parquet(root/(split+".parquet"))
        require(t.schema==SCHEMA, f"Unexpected Mini schema {t.schema}")
        rows[split] = []
        for i,r in enumerate(t.iter_rows(named=True)):
            m = dict(byrow[split,i])
            a = RAW.fullmatch(m["original"])
            require(a is not None,"Unexpected Mini original "+m["original"])
            k = int(a[1])
            require(k not in frame_split, f"Duplicate frame in Mini: {k}")
            frame_split[k]=split
            label = json.loads(r["label"][0])
            require(label=={f:m[f] for f in FIELDS} and label["category"] in CATS, f"Bad Mini index row {split} {i}")
            with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                require(im.size==(384,384) and im.mode=="RGB",f"Invalid Mini image {split} {i}")
            m.update(source="aqua_mini",frame_group="mini",query_box=re.search(r"\[\d+,\d+,\d+,\d+\]",r["query"])[0])
            rows[split].append((r,m))
    require(len(index)==len(frame_split),"Mini index and Parquet sizes differ")
    return frame_split,rows,meta


def assign(archive, mini, args):
    raw, ann = archive.raw,archive.ann
    pairs = sorted(raw.keys() & ann.keys())
    require(pairs, "No image and annotation IDs match")
    group = lambda i:(i-1)//args.group
    groups = sorted({group(i) for i in pairs})
    random.Random(args.seed).shuffle(groups)
    hold = max(1,round(len(groups)*0.10)) if len(groups)>=3 else 0
    plan = {n:("test" if j<hold else "val" if j<hold*2 else "train") for j,n in enumerate(groups)}
    split = {k:plan[group(k)] for k in pairs}
    excluded = defaultdict(list)
    excluded["image_without_annotation"] = sorted(raw.keys()-ann.keys())
    excluded["annotation_without_image"] = sorted(ann.keys()-raw.keys())
    near = {i+d for i in mini for d in range(-args.gap,args.gap+1)}
    def sig(i):
        return raw[i]["size"],raw[i]["crc"]
    # File length + CRC are central-directory values. Conservative on collisions.
    seen = {sig(i) for i in raw.keys() & near}
    chosen = []
    for k in pairs:
        if k in mini:
            reason = "mini_original"
        elif k in near:
            reason = "mini_neighbor"
        elif sig(k) in seen:
            reason = "repeated_image_crc_size"
        elif any(split.get(k+d, split[k])!=split[k] for d in range(-args.gap,args.gap+1)):
            reason = "split_boundary"
        else:
            seen.add(sig(k))
            chosen.append((k,split[k],group(k)))
            continue
        excluded[reason].append(k)
    eligible=len(chosen)
    if args.limit:
        chosen=chosen[:args.limit]
    require(chosen,"No new pairs remain after isolation. Check whether more raw images/annotations are needed.")
    return chosen,dict(excluded),plan,eligible


def canon(raw):
    require(isinstance(raw,str),f"Expected named category, got {raw!r}")
    name=raw.casefold().strip()
    require(name in (*CATS,"background"),f"Unknown category {raw!r}. No label inference permitted.")
    return name


def map_classes(entries):
    require(isinstance(entries,list),"Expected a COCO categories list")
    mapping={}
    for c in entries:
        require(isinstance(c,dict) and "id" in c and "name" in c,"Category mapping requires id and name")
        k=str(c["id"])
        require(k not in mapping,"Duplicate category id "+k)
        mapping[k]=canon(c["name"])
    return mapping


def named(obj, mapping):
    labels = [canon(obj[k]) for k in ("category_name","class_name","label","category") if isinstance(obj.get(k),str) and obj[k].strip() and not obj[k].strip().isdigit()]
    if "category_id" in obj:
        key = str(obj["category_id"])
        if key in mapping:
            labels.append(mapping[key])
        elif mapping or not labels:
            raise ValueError(f"Unmapped category_id={key}. Supply --class-map JSON with source-documented ID-to-name pairs.")
    require(len(set(labels))==1, f"Missing or conflicting category labels ({labels}); keys={sorted(obj)}")
    return labels[0]


def shape_points(poly):
    """Read an explicit list of pixel vertices; accept COCO flat or pair forms."""
    require(isinstance(poly,list),"Expected a polygon list")
    if not poly:
        return []
    if all(isinstance(e,(float,int)) and not isinstance(e,bool) for e in poly):
        return list(zip(poly[::2],poly[1::2])) if len(poly)%2==0 else []
    if all(isinstance(p,list) and len(p)==2 and all(isinstance(i,(float,int)) and not isinstance(i,bool) for i in p) for p in poly):
        return [tuple(p) for p in poly]
    raise ValueError("Unsupported vertex representation, expected pixel coordinates")


def parse_document(doc, frame, wh, external):
    require(isinstance(doc,dict),f"Expected annotation object, got {type(doc).__name__}")
    mapping = dict(external)
    if "categories" in doc:
        for key,name in map_classes(doc["categories"]).items():
            require(mapping.get(key,name)==name,"Conflicting category maps for id "+key)
            mapping[key]=name
    image=doc
    if "images" in doc:
        require(isinstance(doc["images"],list) and len(doc["images"])==1,"Expected exactly one COCO image per per-frame JSON")
        image=doc["images"][0]
    if "image" in doc and isinstance(doc["image"],dict):
        image=doc["image"]
    for keys in [("width","height"),("imageWidth","imageHeight")]:
        if all(k in image for k in keys):
            require(tuple(int(image[k]) for k in keys)==wh,f"Annotation dimensions differ from source {wh}")
    for field in ("file_name","imagePath","image_name","filename"):
        if field in image and image[field]:
            ref=re.fullmatch(r"dal_img_(\d+)(?:\.jpe?g|_jpg\.rf\.[A-Za-z0-9_-]+\.jpg)",str(image[field]).replace("\\","/").split("/")[-1],re.I)
            require(ref is not None and int(ref[1])==frame,f"Image name mismatch {image[field]!r}, expected frame {frame}")
    if "instances" in doc:
        objects=doc["instances"]
        require(isinstance(objects,list) and doc.get("num_instances")==len(objects),"Aqua instance count mismatch")
        ref=re.fullmatch(r"dal_img_instance_(\d+)\.png",image.get("instance_mask",""),re.I)
        require(ref is not None and int(ref[1])==frame,"Aqua instance mask ID mismatch")
        require(set(mapping.values())==set(CATS),"Unexpected Aqua categories")
        style="aqua"
    elif "annotations" in doc:
        objects=doc["annotations"]
        style="coco"
    elif "shapes" in doc:
        objects=doc["shapes"]
        style="labelme"
    else:
        raise ValueError(f"Unrecognized instance JSON. Root keys: {sorted(doc)}")
    require(isinstance(objects,list), "Expected list of per-image instances")
    for seq,obj in enumerate(objects):
        require(isinstance(obj,dict),"Expected per-instance objects")
        if "id" in image and "image_id" in obj:
            require(str(image["id"])==str(obj["image_id"]), "COCO image id mismatch")
        label=named(obj,mapping)
        item_id=obj.get("instance_id",obj.get("id",seq))
        if label=="background":
            yield item_id,label,[],False
            continue
        if style=="aqua" and "points" in obj:
            require(obj.get("type")=="polygon","Unexpected Aqua point annotation")
            polygons=[shape_points(obj["points"])]
        elif style=="labelme":
            require(obj.get("shape_type","polygon")=="polygon", "LabelMe shape is not a polygon")
            polygons=[shape_points(obj["points"])]
        else:
            require("segmentation" in obj, f"Missing 'segmentation'. Instance keys: {sorted(obj)}")
            p=obj["segmentation"]
            require(isinstance(p,list), "COCO RLE is not supported, expected polygon list")
            if p and (isinstance(p[0],(int,float)) or (isinstance(p[0],list) and len(p[0])==2)):
                p=[p]
            polygons=[shape_points(v) for v in p]
        yield item_id,label,polygons,bool(obj.get("iscrowd",0))


def box_from(poly, width, height):
    good=[]
    for pts in poly:
        if len(pts)<3 or not all(math.isfinite(x) and math.isfinite(y) for x,y in pts):
            continue
        if all(0<=x<=1 and 0<=y<=1 for x,y in pts):
            raise ValueError("Coordinates appear normalized; explicit pixel-space format required")
        pts=[(min(width,max(0,x)),min(height,max(0,y))) for x,y in pts]
        area2=abs(sum(x*v-y*u for (x,y),(u,v) in zip(pts,pts[1:]+pts[:1])))
        if len(set(pts))>=3 and area2>1e-6:
            good.extend(pts)
    if not good:
        return None
    xs,ys=zip(*good)
    return min(xs),min(ys),max(xs),max(ys)


def crop(im,box):
    x,y,x2,y2=box
    w,h=x2-x,y2-y
    side=max(144,2*round(max(w,h)*3.5/2))
    side=max(math.ceil(max(w,h)),min(side,max(144,min(im.size))))
    left=round((x+x2-side)/2)
    top=round((y+y2-side)/2)
    if side<=im.width:
        left=min(im.width-side,max(left,0))
    if side<=im.height:
        top=min(im.height-side,max(top,0))
    norm = [max(0,min(1000,round((v-origin)*1000/side))) for v,origin in zip(box,[left,top,left,top])]
    if norm[0]>=norm[2] or norm[1]>=norm[3]:
        return None
    patch = im.crop((left,top,left+side,top+side)).resize((384,384),Image.Resampling.LANCZOS)
    buff=io.BytesIO()
    patch.save(buff,format="JPEG",quality=92,subsampling=0)
    return buff.getvalue(),[left,top,side,side],norm


def process_frame(ar, item, external, skipped):
    k,split,group=item
    src=ar.raw[k]
    original=src["base"]
    def skip(reason,inst=None):
        skipped.append({"frame":k,"original":original,"split":split,"instance_id":inst,"reason":reason})
    try:
        doc=json.loads(ar.get(ar.ann[k]).decode("utf-8-sig"))
        try:
            with Image.open(io.BytesIO(ar.get(src))) as image:
                im=image.convert("RGB")
        except (UnidentifiedImageError,OSError):
            skip("image_decode_failure")
            return []
        objects=list(parse_document(doc,k,im.size,external))
        if not any(cat!="background" for _,cat,_,_ in objects):
            skip("annotated_negative")
            return []
        out=[]
        visited={}
        by_box=defaultdict(set)
        ready=[]
        for ident,cat,polys,crowd in objects:
            if cat=="background":
                skip("background",ident)
                continue
            if crowd:
                skip("crowd",ident)
                continue
            box=box_from(polys,*im.size)
            if box is None:
                skip("invalid_polygon",ident)
                continue
            by_box[box].add(cat)
            ready.append((ident,cat,box))
        for ident,cat,box in ready:
            if len(by_box[box])>1:
                skip("conflicting_box_labels",ident)
                continue
            if box in visited:
                skip("duplicate_box",ident)
                continue
            visited[box]=cat
            result=crop(im,box)
            if not result:
                skip("collapsed_coordinate",ident)
                continue
            jpeg,bounds,norm=result
            qbox=compact(norm)
            answer={"category":cat}
            data={"image":{"bytes":jpeg,"path":None},"query":PROMPT.format(box=qbox),"label":[compact(answer)]}
            x,y,x2,y2=box
            index=dict(split=split,original=original,instance_id=ident,category=cat,
                bbox_xywh=compact([round(v,6) for v in (x,y,x2-x,y2-y)]),
                crop_xywh=compact(bounds),source="aquaplasticwaste_v1",frame_group=group,query_box=qbox)
            out.append((data,index))
        if not out:
            skip("no_usable_instance")
        return out
    except Exception as exc:
        raise ValueError(f"Frame {k} ({ar.ann[k]['name']}): {exc}") from exc


def write_part(folder, key, samples, skipped):
    index=[]
    paths={}
    for s in SPLITS:
        if not samples[s]:
            continue
        data,rows=zip(*samples[s])
        index.extend(rows)
        path=folder/f"{key}-{s}.part"
        tmp=path.with_suffix(".writing")
        pl.DataFrame(data,schema=SCHEMA).write_parquet(tmp,compression="uncompressed",statistics=False,row_group_size=64)
        tmp.replace(path)
        paths[s]={"filename":path.name,"bytes":path.stat().st_size,"rows":len(data)}
    summary={"parts":paths,"index":index,"skipped":skipped}
    save_json(folder/f"{key}.json",summary)
    return summary


def valid_part(folder,key):
    path=folder/f"{key}.json"
    if not path.exists():
        return None
    info=parse_json(path)
    for part in info["parts"].values():
        p=folder/part["filename"]
        if not (p.is_file() and p.stat().st_size==part["bytes"]):
            return None
    return info


def write_dataset(out, folder, parts, metadata):
    for s in SPLITS:
        files=[p["parts"][s] for p in parts if s in p["parts"]]
        paths=[folder/item["filename"] for item in files]
        tmp=out/f".{s}.writing"
        pl.scan_parquet(paths,glob=False,parallel="none",cache=False,low_memory=True).sink_parquet(
            tmp,compression="uncompressed",statistics=False,row_group_size=64,
            metadata=metadata,maintain_order=True,engine="streaming")
        expected=sum(item["rows"] for item in files)
        require(pl.scan_parquet(tmp).select(pl.len()).collect().item()==expected,f"Row count mismatch for {s}")
        m=pl.read_parquet_metadata(tmp)
        require(all(m.get(k)==v for k,v in metadata.items()),f"Metadata missing for {s}")
        require(pl.read_parquet_schema(tmp)==SCHEMA,f"Written Parquet schema changed for {s}")
        tmp.replace(out/f"{s}.parquet")
        log(event="split",split=s,rows=expected,bytes=(out/f"{s}.parquet").stat().st_size)


def summarize(parts, mini, out, info, args):
    counts={s:Counter() for s in SPLITS}
    cats={s:Counter() for s in SPLITS}
    frames={s:set() for s in SPLITS}
    originals={}
    skipped=Counter()
    meta=out/"_metadata"
    with (meta/"targets.csv.writing").open("w",newline="",encoding="utf8") as ft, (meta/"skipped.csv.writing").open("w",newline="",encoding="utf8") as fs:
        targets=csv.DictWriter(ft,fieldnames=INDEX)
        targets.writeheader()
        rejects=csv.DictWriter(fs,fieldnames=["frame","original","split","instance_id","reason"])
        rejects.writeheader()
        for reason,ids in info["excluded_frames"].items():
            for k in ids:
                rejects.writerow(dict(frame=k,reason=reason))
                skipped[reason]+=1
        for p in parts:
            for item in p["skipped"]:
                rejects.writerow(item)
                skipped[item["reason"]]+=1
            for entry in p["index"]:
                s=entry["split"]
                source=entry["source"]
                k=int(RAW.fullmatch(entry["original"])[1])
                require(originals.setdefault(k,s)==s,f"Duplicate original in another split: {k}")
                if source=="aquaplasticwaste_v1":
                    require(k not in mini,f"Mini frame reused: {k}")
                frames[s].add(k)
                targets.writerow(dict(entry,row=sum(counts[s].values())))
                counts[s][source]+=1
                cats[s][entry["category"]]+=1
    for name in ("targets.csv","skipped.csv"):
        (meta/(name+".writing")).replace(meta/name)
    for k,s in originals.items():
        for d in range(1,args.gap+1):
            if k in mini and k+d in mini:
                continue
            require(originals.get(k+d,s)==s,f"Neighbor leakage {k}, {k+d}")
    info["skipped_by_reason"]=dict(skipped)
    info["splits"]={s:dict(rows=sum(counts[s].values()),originals=len(frames[s]),by_source=dict(counts[s]),
                           by_category=dict(cats[s]),bytes=(out/f"{s}.parquet").stat().st_size) for s in SPLITS}
    info["new_rows"]=sum(counts[s]["aquaplasticwaste_v1"] for s in SPLITS)
    info["all_rows"]=sum(sum(v.values()) for v in counts.values())
    require(info["new_rows"]>0, "No usable new instances. Review _metadata/skipped.csv and annotation schema.")
    info["checks"]={"one_split_per_original":True,"mini_originals_not_reused":True,"neighbor_gap_checked":True,
                    "hf_and_arrow_metadata_match":True}
    return info


def readme(info):
    config="\n".join(f"  - split: {s}\n    path: {s}.parquet" for s in SPLITS)
    tab="\n".join(f"| {k} | {v['originals']} | {v['by_source'].get('aqua_mini',0)} | {v['by_source'].get('aquaplasticwaste_v1',0)} | {v['rows']} |" for k,v in info["splits"].items())
    mode="受限试跑子集" if info["limit"] else "按原图分组的训练集"
    return f"""---
license: cc-by-4.0
language:
- zh
configs:
- config_name: default
  data_files:
{config}
---

# AquaPlasticWaste 2026 与 Aqua Mini 联合指令数据

本次生成的是{mode}。目标是根据裁剪图和图中位置，回答指定目标的类别或多项属性。

| 划分 | 来源图数 | Mini 六字段 | 新增单字段 | 合计 |
| --- | ---: | ---: | ---: | ---: |
{tab}

图像以 JPEG 格式保存为 384 × 384 RGB。image 采用 Hugging Face Image 类型。
query 给出目标左上、右下坐标，各轴归一化至 0–1000。
label 是仅含一个 JSON 字符串的列表。训练时应按每一条指令区分字段数量。

新增样本仅监督原始标注中的 category。新目标根据有效实例多边形的像素外接框定位。
以目标框中心裁剪约 3.5 倍长边的正方形，通常最小 144 像素。靠近边界时移动裁剪框，过大的裁剪框按原图限制。
Aqua Mini 中六字段样本及原始划分沿用之前版本。类别以外五项为 AI 补标，未经人工独立复核。
负样本、重复图和无效多边形只记录在质量统计中。单目标分类任务并未评估整图检测或真实抓取成功率。

新增样本按文件名中的连续帧编号每 {info["group"]} 帧分组，固定种子为 {info["seed"]}。
排除 Mini 原图和前后 {info["gap"]} 帧，另对跨集合边界做间隔隔离，对文件大小与 CRC 一致的原图去重。
帧号仅作为相邻关系的近似，不能保证其他相似场景不会跨集合出现。该划分为本项目生成，不等同于论文的官方划分。
_metadata/targets.csv 包含行号、来源、原图、目标框和裁剪框。quality.json、skipped.csv 记录样本统计和过滤原因。

## 来源

Veningston K, Ahsan Ul Haq, Shafiya Mushtaq, Dinesh Kumar R (2026).
[Multi-Task UAV Dataset for Floating Plastic Waste Detection in the Kashmir Region (AquaPlasticWaste 2026), v1](https://data.mendeley.com/datasets/zshjxgfmc3/1).
Mendeley Data, DOI [10.17632/zshjxgfmc3.1](https://doi.org/10.17632/zshjxgfmc3.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Aqua Mini](https://github.com/ostinato-labs/vlm-sft/tree/4516dc70757c6f92dc8bf797d06759c50687cbac/data/aqua_mini) 沿用原数据集许可。
"""


def convert(args,ar):
    started=time.monotonic()
    mini,rows,metadata=mini_data(args.mini)
    chosen, excluded, plan, available=assign(ar,mini,args)
    external={}
    if args.class_map:
        raw=parse_json(args.class_map)
        require(isinstance(raw,dict),"--class-map expects an explicit JSON object mapping source IDs to names")
        external={str(k):canon(v) for k,v in raw.items()}
        require(set(CATS).issubset(external.values()), "Class map must document all six known categories")
    stamp=hashlib.sha256(Path(__file__).read_bytes())
    for p in [args.mini/"_metadata/targets.csv",*(args.mini/(s+".parquet") for s in SPLITS)]:
        stamp.update(p.read_bytes())
    for inventory in (ar.raw,ar.ann):
        for k,r in sorted(inventory.items()):
            stamp.update(compact([k,r["name"],r["size"],r["crc"]]).encode())
    stamp.update(compact([args.seed,args.gap,args.group,args.limit,args.chunk,external]).encode())
    token=stamp.hexdigest()
    out=args.out
    meta=out/"_metadata"
    work=meta/"_parts"
    tag=meta/"conversion.json"
    if tag.exists():
        require(parse_json(tag).get("signature")==token,"Existing output is for different inputs or parameters. Choose a different --out.")
        if (meta/"quality.json").is_file():
            q=parse_json(meta/"quality.json")
            if (out/"README.md").is_file() and all((out/f"{s}.parquet").is_file() and (out/f"{s}.parquet").stat().st_size==q["splits"][s]["bytes"] for s in SPLITS):
                log(event="already_complete",rows=q["all_rows"],out=str(out))
                return
    else:
        require(not out.exists() or not any(out.iterdir()),"Output directory is not empty. Use an empty --out.")
        meta.mkdir(parents=True,exist_ok=True)
        save_json(tag,{"signature":token})
    work.mkdir(exist_ok=True)
    info=dict(archive=ar.mode,source="10.17632/zshjxgfmc3.1",signature=token,seed=args.seed,group=args.group,gap=args.gap,limit=args.limit,
              raw_images=len(ar.raw),instance_json=len(ar.ann),matched_images=len(ar.raw.keys() & ar.ann.keys()),excluded_frames=excluded,
              eligible_originals=available,selected_originals=len(chosen),groups=plan,external_class_map=external)
    log(event="start",archive=ar.mode,source_images=len(ar.raw),jsons=len(ar.ann),eligible=available,selected=len(chosen),mini=len(mini))
    parts=[valid_part(work,"mini") or write_part(work,"mini",rows,[])]
    del rows
    new_count=0
    for start in range(0,len(chosen),args.chunk):
        key=f"{start:07d}"
        batch=chosen[start:start+args.chunk]
        piece=valid_part(work,key)
        resumed=piece is not None
        if not piece:
            samples=defaultdict(list)
            skipped=[]
            for item in batch:
                samples[item[1]].extend(process_frame(ar,item,external,skipped))
            piece=write_part(work,key,samples,skipped)
            del samples
        parts.append(piece)
        new_count+=len(piece["index"])
        if start==0 or start//args.chunk%4==3 or start+len(batch)==len(chosen):
            log(event="crops",frames=start+len(batch),total=len(chosen),new_rows=new_count,
                elapsed_sec=round(time.monotonic()-started,1),resumed=resumed)
    require(new_count>0,"No usable new instances; review the annotation format and selected frame range.")
    write_dataset(out,work,parts,metadata)
    report=summarize(parts,mini,out,info,args)
    save_text(out/"README.md",readme(report))
    save_json(meta/"quality.json",report)
    for piece in parts:
        for part in piece["parts"].values():
            p=work/part["filename"]
            if p.parent==work and p.suffix==".part":
                p.unlink(missing_ok=True)
    for key in ["mini",*(f"{k:07d}" for k in range(0,len(chosen),args.chunk))]:
        (work/f"{key}.json").unlink(missing_ok=True)
    if not any(work.iterdir()):
        work.rmdir()
    log(event="complete",all_rows=report["all_rows"],new_rows=report["new_rows"],splits=report["splits"],
        elapsed_sec=round(time.monotonic()-started,1),out=str(out))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip",type=Path,required=True,help="Complete Mendeley v1 ZIP archive")
    ap.add_argument("--out",type=Path,required=True,help="Fresh directory, or an interrupted run with identical inputs")
    ap.add_argument("--mini",type=Path,default=MINI)
    ap.add_argument("--class-map",type=Path,help="Source-documented JSON ID-to-category map, when absent from per-image annotations")
    ap.add_argument("--limit",type=int,default=0,help="Process at most N new original images. Default is all.")
    ap.add_argument("--chunk",type=int,default=24,help="Number of originals per recoverable part")
    ap.add_argument("--group",type=int,default=100)
    ap.add_argument("--gap",type=int,default=2)
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    require(args.chunk>=1 and args.limit>=0 and args.gap>=0 and args.group>2*args.gap,"Invalid chunk, limit, group or gap")
    require(args.mini.resolve()!=args.out.resolve(),"Output cannot overwrite the Mini dataset")
    archive=Archive(args.zip)
    try:
        convert(args,archive)
    finally:
        archive.close()


if __name__=="__main__":
    main()
