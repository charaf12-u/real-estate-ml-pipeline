from src.logger import log_info
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT



def generate_ml_report( regression_results, classification_results, top_features ):

    doc = Document()

    # --> Global Style
    style = doc.styles['Normal']
    style.font.name = 'Calibri'
    style.font.size = Pt(11)

    # --> Title
    title = doc.add_heading( 'Machine Learning Project Results', level=1)
    title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    title.runs[0].font.size = Pt(24)
    title.runs[0].font.bold = True
    title.runs[0].font.color.rgb = RGBColor(0, 51, 102)

    subtitle = doc.add_paragraph( 'Real Estate Machine Learning Pipeline')
    subtitle.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    subtitle.runs[0].italic = True
    subtitle.runs[0].font.size = Pt(12)

    doc.add_paragraph('')

    # --> Regression Results
    reg_title = doc.add_heading( 'Regression Results', level=2 )
    reg_title.runs[0].font.color.rgb = RGBColor(0, 102, 204)
    table = doc.add_table( rows=1, cols=5 )
    hdr = table.rows[0].cells
    headers = [ 'Model', 'MAE', 'MSE','RMSE','R2']

    for i, h in enumerate(headers):
        hdr[i].text = h

    for model_name, metrics in regression_results.items():

        row = table.add_row().cells
        row[0].text = model_name
        row[1].text = str(round(metrics['MAE'], 4))
        row[2].text = str(round(metrics['MSE'], 4))
        row[3].text = str(round(metrics['RMSE'], 4))
        row[4].text = str(round(metrics['R2'], 4))

    # --> Classification Results
    class_title = doc.add_heading( 'Classification Results', level=2 )
    class_title.runs[0].font.color.rgb = RGBColor(0, 102, 204)
    table2 = doc.add_table( rows=1, cols=6)
    hdr2 = table2.rows[0].cells
    headers2 = [ 'Model', 'Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC' ]

    for i, h in enumerate(headers2):
        hdr2[i].text = h

    for model_name, metrics in classification_results.items():

        row = table2.add_row().cells
        row[0].text = model_name
        row[1].text = str(round(metrics['Accuracy'], 4))
        row[2].text = str(round(metrics['Precision'], 4))
        row[3].text = str(round(metrics['Recall'], 4))
        row[4].text = str(round(metrics['F1-score'], 4))
        row[5].text = str(round(metrics['ROC-AUC'], 4))

    # --> Top Features
    feature_title = doc.add_heading( 'Top Features', level=2 )
    feature_title.runs[0].font.color.rgb = RGBColor(0, 102, 204)
    table3 = doc.add_table( rows=1, cols=2 )
    hdr3 = table3.rows[0].cells
    hdr3[0].text = 'Feature'
    hdr3[1].text = 'Importance'

    for feature, importance in top_features:

        row = table3.add_row().cells
        row[0].text = feature
        row[1].text = str(round(importance, 4))

    # --> Conclusion
    conclusion_title = doc.add_heading( 'Conclusion', level=2 )
    conclusion_title.runs[0].font.color.rgb = RGBColor(0, 102, 204)

    doc.add_paragraph(
        'The machine learning pipeline was successfully executed including '
        'data cleaning, feature engineering, scaling, regression, '
        'classification and model evaluation.'
    )

    # --> Add a page break before final note
    doc.add_page_break()
    final_note = doc.add_paragraph()
    final_note.add_run( 'Generated Automatically by the ML Pipeline' ).bold = True
    final_note.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    doc.save('docs/ml_report.docx')

    log_info('Report generated successfully')
