import uvicorn

if __name__ == "__main__":
    # i want to run the web server using uvicorn (api is inside the variable app within the file app.py within the folder app)
    # host 0.0.0.0 means any available domain which means localhost in this case
    uvicorn.run("app.app:app", host="127.0.0.1", port=8000, reload=True)
    
