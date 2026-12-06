# LAB03 Notes

```text
       upload.py / download.py
              |          |
        SQL over TLS    S3 API (HTTP)
              |          |
       PostgreSQL       RustFS
       node1 / node2
              |          |
       shared-data    object-data
          volume         volume
```

`common.py`: `connect_db()` : connects to the postgreSQL database through a psycopg connection and returns a connection object. `s3_client()` : connects to RustFS through the s3 api and returns a boto3 S3 client object. postgreSQL stores the file metadata and the object key, while rustfs stores the actual file bytes. The volumes keep the data persistent and the postgreSQL nodes share the same volume so only one node should run at a time.

`upload.py 1 report.pdf`: `upload()` : takes the student id and file path, reads the file bytes, calculates the sha-256 checksum determines the mime type, and creates a unique key using uuid. Then it uploads the file bytes to the `lab03` bucket in rustfs using `put_object()`. After that, it connects to postgreSQL and inserts the file metadata and object key into the database using `INSERT ... RETURNING id`. If the database insertion fails, it deletes the uploaded object from RustFS and raises the error again. Finally, it returns the `doc_id`, file size, and key.

**Failure case (student 99 does not exist):** The first storage operation, `put_object()`, succeeds and uploads the file to rustfs. Then, the SQL `INSERT` fails because student 99 does not exist in the students table. The script calls `delete_object()` to remove the uploaded file and then raises the error again. However, the cleanup may not happen if the program stops after uploading the file but before entering the SQL `try` block.

`download.py <document_id>`: `download()` : first checks postgreSQL for the document id and retrieves the file name, bucket, object key, and stored sha-256 checksum. If no document exists with that ID, it displays an error message. Otherwise, it fetches the file bytes from RustFS using `get_object()` and compares the downloaded file's SHA-256 checksum with the stored checksum to check if it is the same uploaded file. If the checksum matches, it saves the file to the `downloads/` directory. If it does not match, it exits with a checksum error without saving the file.


## Part D 

**Q1:** `sslmode="verify-full"` checks that the postgreSQL server certificate is signed by a trusted CA and that the server hostname matches the one in the connection settings. But `sslmode="require"` only makes sure the connection is encrypted without checking the hostname so it does not fully guarantee that we are connecting to the correct server.

**Q2:** In `upload.py`, the file is uploaded to s3 first then its metadata is inserted into postgreSQL if the SQL insert fails the script tries to delete the uploaded file from s3 to avoid leaving a file without a database record. However, this is not a single atomic transaction because postgreSQL and rustfs are separate systems so rolling back the SQL transaction does not undo the s3 upload the delete operation is just a cleanup step and it can fail too.