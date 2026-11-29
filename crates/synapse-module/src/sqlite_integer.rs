use std::num::TryFromIntError;

use rusqlite::{Error, Result, Row};

pub(crate) fn sql_i64(value: impl TryInto<i64, Error = TryFromIntError>) -> Result<i64> {
    value
        .try_into()
        .map_err(|error| Error::ToSqlConversionFailure(Box::new(error)))
}

fn sql_u64(value: i64, column: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::IntegralValueOutOfRange(column, value))
}

pub(crate) fn row_u64(row: &Row<'_>, column: usize) -> Result<u64> {
    sql_u64(row.get(column)?, column)
}

pub(crate) fn row_optional_u64(row: &Row<'_>, column: usize) -> Result<Option<u64>> {
    row.get::<_, Option<i64>>(column)?
        .map(|value| sql_u64(value, column))
        .transpose()
}
