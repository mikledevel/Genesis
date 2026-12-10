"""Принадлежащие пользователю исходные таблицы и их явное удаление."""
from fastapi import APIRouter,Depends,HTTPException
from app.core.auth import get_current_user_id
from app.db.database import GenesisDB

router=APIRouter()


@router.get('/api/datasets')
def datasets(user_id: str=Depends(get_current_user_id)):
    return {'datasets':GenesisDB().list_owned_datasets(user_id)}


@router.delete('/api/datasets/{dataset_id}')
def delete_dataset(dataset_id: str,user_id: str=Depends(get_current_user_id)):
    try:
        return GenesisDB().delete_owned_dataset(user_id,dataset_id)
    except KeyError:
        raise HTTPException(status_code=404,detail='Dataset not found') from None
    except ValueError as error:
        raise HTTPException(status_code=409,detail=str(error)) from None
    except OSError:
        raise HTTPException(status_code=503,detail='Could not remove the source file. Please retry.') from None
