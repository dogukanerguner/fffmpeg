//! The `data` muxer: the packets of one stream, written one after the other without any
//! framing (`-map 0:d -c copy -f data out.bin`).
use fffmpeg_core::{Error, Metadata, Muxer, Options, Output, Packet, Result, Stream};

struct DataMuxer {
    out: Output,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(DataMuxer { out }))
}

impl Muxer for DataMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 {
            return Err(Error::arg("data: this muxer supports only one stream"));
        }
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        self.out.write(&packet.data)
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::SharedBuf;
    use fffmpeg_core::{CodecId, CodecParameters, Rational};

    #[test]
    fn concatenates_packets() {
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        let st = Stream::new(0, CodecParameters::new(CodecId::BinData), Rational::MILLIS);
        assert!(m.write_header(&[st.clone(), st.clone()], &Metadata::new()).is_err());
        m.write_header(&[st], &Metadata::new()).unwrap();
        m.write_packet(&Packet::new(0, vec![1, 2])).unwrap();
        m.write_packet(&Packet::new(0, vec![3])).unwrap();
        m.write_trailer().unwrap();
        assert_eq!(buf.take(), vec![1, 2, 3]);
    }
}
