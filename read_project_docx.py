import docx
import os

def read_docx(file_path):
    doc = docx.Document(file_path)
    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text)
    return '\n'.join(full_text)

if __name__ == "__main__":
    path = r"c:\Users\user\Desktop\UPB\NN\First Semester\Project\project.docx"
    content = read_docx(path)
    with open("project_full_content.txt", "w", encoding="utf-8") as f:
        f.write(content)
    print("Content written to project_full_content.txt")
