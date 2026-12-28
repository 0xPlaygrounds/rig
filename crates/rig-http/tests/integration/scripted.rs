use futures::{Stream, StreamExt, executor::block_on, stream};
use rig_http::http_client::{
    BodyEnd, Bytes, DynHttpClient, Error, HttpClientExt, Request, RequestBody, Response,
    ResponseBody,
};
use rig_http::wasm_compat::WasmCompatSend;

enum Script {
    Whole(Bytes),
    Interrupted,
}

impl HttpClientExt for Script {
    fn send(
        &self,
        _: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let body = match self {
            Self::Whole(bytes) => ResponseBody::Complete(bytes.clone()),
            Self::Interrupted => ResponseBody::stream(stream::iter([
                Ok(Bytes::from_static(b"\xff")),
                Ok(Bytes::from_static(b"\0b")),
                Err(Error::StreamEnded),
            ])),
        };
        std::future::ready(Ok(Response::new(body)))
    }
}

fn request() -> Request<RequestBody> {
    Request::new(RequestBody::Bytes(Bytes::new()))
}

#[test]
fn a_complete_body_yields_one_chunk_even_when_empty() {
    for bytes in [Bytes::new(), Bytes::from_static(b"raw")] {
        let sent = Script::Whole(bytes.clone()).send(request());
        assert!(block_on(sent).is_ok_and(|response| {
            let mut body = response.into_body();
            body.size_hint() == (1, Some(1))
                && matches!(block_on(body.next()), Some(Ok(chunk)) if chunk == bytes)
                && body.size_hint() == (0, Some(0))
                && block_on(body.next()).is_none()
        }));
    }
}

#[test]
fn a_full_prefix_does_not_decide_why_the_read_ended() {
    for limit in 0..=4 {
        let bytes = Bytes::from_static(b"body");
        let single = ResponseBody::Complete(bytes.clone());
        let split =
            ResponseBody::stream(stream::iter([Ok(bytes.slice(..2)), Ok(bytes.slice(2..))]));
        for body in [single, split] {
            let read = block_on(body.read_bounded(limit));
            assert_eq!(read.bytes, bytes.slice(..limit));
            assert_eq!(matches!(read.end, BodyEnd::Complete), limit == bytes.len());
            assert_eq!(matches!(read.end, BodyEnd::Truncated), limit < bytes.len());
        }
    }
}

#[test]
fn replay_preserves_the_chunk_boundary_and_the_late_error() {
    let client = DynHttpClient::new(Script::Interrupted);
    for _ in 0..2 {
        let result = block_on(async {
            let mut body = client.send(request()).await?.into_body();
            let first = body.next().await.transpose()?;
            Ok::<_, Error>((first, body.read_bounded(2).await))
        });
        assert!(result.is_ok_and(|(first, rest)| {
            first.as_deref() == Some(b"\xff".as_slice())
                && rest.bytes.as_ref() == b"\0b"
                && matches!(rest.end, BodyEnd::Failed(Error::StreamEnded))
        }));
    }
}
