from flask import Flask, render_template, request, redirect, url_for, send_file, flash
import os
import json
import pandas as pd
from werkzeug.utils import secure_filename

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), '..', 'uploads')
OUTPUT_FOLDER = os.path.join(os.path.dirname(__file__), '..', 'output')
ALLOWED_EXTENSIONS = {'pdf', 'jpg', 'jpeg', 'png'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'supersecretkey'

# Helper to check allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    uploaded_invoice = None
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            flash('File uploaded successfully!')

            # Process the uploaded file via API
            import requests
            try:
                response = requests.post('http://127.0.0.1:8080/process-existing')
                if response.status_code == 200:
                    result = response.json()
                    # Find the output file for the uploaded invoice
                    for entry in result.get('results', []):
                        if entry.get('pdf_file') == filename:
                            output_files = entry.get('mapped_output_files', [])
                            if output_files:
                                # Load the first output JSON for display
                                json_path = output_files[0]
                                with open(json_path, 'r') as jf:
                                    uploaded_invoice = json.load(jf)
                else:
                    flash('Invoice processing failed!')
            except Exception as e:
                flash(f'Error processing invoice: {e}')
    return render_template('upload.html', uploaded_invoice=uploaded_invoice)

@app.route('/invoices')
def show_invoices():
    # Show only the most recently created output JSON
    invoices = []
    output_jsons = [f for f in os.listdir(OUTPUT_FOLDER) if f.endswith('.json')]
    if output_jsons:
        latest_json = max(output_jsons, key=lambda f: os.path.getctime(os.path.join(OUTPUT_FOLDER, f)))
        with open(os.path.join(OUTPUT_FOLDER, latest_json), 'r') as f:
            data = json.load(f)
            invoices.append(data)
    return render_template('invoices.html', invoices=invoices)

@app.route('/download_xlsx')
def download_xlsx():
    # Consolidate all invoice fields and line items from all invoices
    all_rows = []
    for fname in os.listdir(OUTPUT_FOLDER):
        if fname.endswith('.json'):
            with open(os.path.join(OUTPUT_FOLDER, fname), 'r') as f:
                data = json.load(f)
                # Add invoice fields (except item_list)
                invoice_row = {k: v for k, v in data.items() if k != 'item_list'}
                all_rows.append(invoice_row)
                # Add line items with invoice_number
                items = data.get('item_list', [])
                for item in items:
                    item_row = item.copy()
                    item_row['invoice_number'] = data.get('invoice_number', '')
                    all_rows.append(item_row)
    # Append new rows if any
    df = pd.DataFrame(all_rows)
    xlsx_path = os.path.join(OUTPUT_FOLDER, 'consolidated_invoices.xlsx')
    df.to_excel(xlsx_path, index=False)
    return send_file(xlsx_path, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

