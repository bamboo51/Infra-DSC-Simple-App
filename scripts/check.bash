uv sync                                  
uv run ruff check .                       
uv run ruff format --check .              
uv run python test_model.py               
uv run python scripts/check_models.py    
uv run python app.py --self-test; echo $LASTEXITCODE   
uv run python app.py                     