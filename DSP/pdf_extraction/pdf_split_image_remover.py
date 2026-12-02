import pymupdf

while True:

    with pymupdf.open(input("PDF file path (drag and drop): ")) as doc:  # open document
        skip_start = int(input("Skip number of pages from beginning: "))
        remove_end = int(input("Number of pages to remove from end: "))
        for i, page in enumerate(doc):
            for img in page.get_images(full=True):
                    page.delete_image(img[0])

        doc.select(range(skip_start, doc.page_count - remove_end))
        doc.save(f"{doc.name[:-4]}_noimage.pdf")
        print(f"Generated file:", f"{doc.name[:-4]}_noimage.pdf\n")