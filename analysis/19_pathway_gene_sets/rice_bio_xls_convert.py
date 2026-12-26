"""Convert Gong S2/S5 sheets once, preserving every cell and recording provenance."""
import csv,hashlib,json
from pathlib import Path
import xlrd
ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'out/reference/gong_csv'
RAW=ROOT.parents[2]/'maize_metabolome_prediction/data/raw/rice210'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for source in sorted(RAW.glob('Gong2013_PNAS_sd0[25]*.xls')):
        book=xlrd.open_workbook(source)
        for i,sh in enumerate(book.sheets()):
            p=DEST/f'{source.stem}_sheet{i}.csv'
            if not p.exists():
                with p.open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.writer(f)
                    for row in range(sh.nrows):w.writerow(sh.row_values(row))
            manifest.append({'source':str(source),'source_sha256':sha(source),'sheet_index':i,'sheet_name':sh.name,'rows':sh.nrows,'columns':sh.ncols,'csv':str(p.relative_to(ROOT)),'csv_sha256':sha(p)})
    (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps([{'csv':r['csv'],'sheet':r['sheet_name'],'rows':r['rows'],'columns':r['columns']} for r in manifest]))
if __name__=='__main__':main()
