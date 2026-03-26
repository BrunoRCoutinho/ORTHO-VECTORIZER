import asyncio
import sys
sys.path.insert(0, ".")
from database import test_connection

async def main():
    ok = await test_connection()
    if ok:
        print("PostGIS conectado com sucesso!")
    else:
        print("Falha na conexao. Verifique se o container esta rodando.")

asyncio.run(main())
