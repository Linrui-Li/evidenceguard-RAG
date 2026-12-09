from sqlalchemy import text

from backend.app.database.connection import engine


def test_database_connection():
    # Act
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT 1")
        )

        value = result.scalar_one()

    # Assert
    assert value == 1

    print(f"Query result: {value}")
    print("PASSED: Database connection")


if __name__ == "__main__":
    test_database_connection()