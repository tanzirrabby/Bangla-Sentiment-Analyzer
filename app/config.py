from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8')

    model_dir: str = Field(default='models/bangla-sentiment-xlmr', alias='MODEL_DIR')
    max_length: int = Field(default=128, alias='MAX_LENGTH')


settings = Settings()
