"""Generate a portable report from the measured investigation, not raw speech."""
from io import BytesIO
from datetime import datetime, timezone
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from investigation import findings, LIMITATION

def pdf_report(r,mode,digest,attribution=None):
    buf=BytesIO(); styles=getSampleStyleSheet(); story=[]
    def p(s,style='BodyText'): story.append(Paragraph(escape(str(s)),styles[style]));story.append(Spacer(1,7))
    def table(rows,widths):
        t=Table(rows,colWidths=widths,repeatRows=1);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#16324a')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef4f7'),colors.white]),('VALIGN',(0,0),(-1,-1),'MIDDLE')]));story.append(t);story.append(Spacer(1,12))
    p('Punjabi VoiceGuard | Investigation report','Title');p(datetime.now(timezone.utc).isoformat(timespec='seconds'));p('Experiment: '+mode.upper());p('Input SHA-256: '+digest)
    p(r['verdict'],'Heading2');p(f"Audio duration: {r['duration']:.2f} s | Analyzed: {r['analyzed']} s | Window: {r['seconds']} s")
    p('Model comparison','Heading2');table([['Model','Synthetic score','Band']]+[[m['name'],f"{m['score']:.2%}",m['label']] for m in r['models']],[175,100,210])
    p('Window investigation','Heading2');table([['Time (s)','Mean score','Agreement']]+[[f"{w['start']:.0f}-{w['end']:.0f}",f"{w['mean']:.2%}" if w['scores'] else 'Not scored',w['verdict']] for w in r['windows']],[100,100,285])
    p('Findings','Heading2')
    for s in findings(r):p(s)
    if attribution:
        p('Local explanation','Heading2');p(attribution)
    p('Limitations','Heading2');p(LIMITATION if mode.startswith('tts') else 'RVC experiment. Validity depends on consent, dataset provenance and independent evaluation. Scores are not calibrated probabilities or forensic proof.');p('Research reference: Ahmad et al., IEEE Access (2025), DOI 10.1109/ACCESS.2025.3571293.')
    SimpleDocTemplate(buf,pagesize=A4,rightMargin=50,leftMargin=50,topMargin=44,bottomMargin=44,title='Punjabi VoiceGuard investigation').build(story)
    return buf.getvalue()
